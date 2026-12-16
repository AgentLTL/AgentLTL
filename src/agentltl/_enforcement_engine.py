"""
agentltl/_enforcement_engine.py — framework-agnostic runtime constraint enforcer.

This is the backend-independent core of the runtime enforcement logic that the
LangChain ``ConstraintEnforcementMiddleware`` implements inline. It has **no
framework dependency** (no langchain/smolagents import) and lazy-imports
``verify_trace`` only when constraints are present, so it is safe to import from
the zero-dependency core or from the native backend.

The native agent loop drives it like this::

    enforcer.reset()
    ...
    decision = enforcer.check(tool_name, tool_args, step_number)
    if decision == "allow":
        result = run_tool(...)
        enforcer.record_completed(tool_name, tool_args, tool_id, result)
    elif decision[0] == "soft_block":
        feedback = decision[1]          # feed back to the model; do NOT execute
    # HARD_STOP / soft-block escalation raise ConstraintViolationError, which the
    # backend's run() catches and reports as the error payload.

The severity semantics (HARD_STOP / SOFT_BLOCK / TOLERATE), soft-block counting
(cumulative / consecutive / hybrid) and the ``get_constraint_status()`` shape are
intentionally identical to the LangChain middleware so behaviour matches across
backends.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

from .enforcement import (
    ConstraintSeverity,
    ConstraintViolation,
    ConstraintViolationError,
    SoftBlockMode,
)

logger = logging.getLogger(__name__)


def _clip(text: str, limit: int = 220) -> str:
    """Shorten an evaluator detail for the secondary violation list.

    These strings embed the full offending call payload -- several hundred
    characters on a FHIR POST -- so an unclipped list of them is mostly a repeated
    copy of what the agent just sent.
    """
    t = " ".join(str(text).split())
    return t if len(t) <= limit else t[: limit - 1] + "\u2026"

# Return type of check(): the literal "allow", or ("soft_block", feedback), or
# ("block_and_warn", feedback), or ("persistent_block", feedback).
Decision = Union[str, Tuple[str, str]]



def _is_irrecoverable(node: Any, _depth: int = 0) -> bool:
    """Can a violation of this formula ever be repaired by a LATER call?

    The safety/liveness split, applied to suppression rather than to blocking.

    * a PROHIBITION -- `Not(Called(x))` -- is permanent: once x has run, nothing
      appended can make it true again;
    * an ORDERING (`Before`) and an upper-bound COUNT (`CalledNTimes` with a `<=`)
      are also monotone: a later call cannot move a first index back or remove a
      call already made;
    * an OBLIGATION (`Called`, `CalledWith`, and everything compiled to the
      format-tolerant `called_with_like`) is NOT permanent -- it reads as failing
      simply because nothing has satisfied it YET, and the candidate call may be
      exactly what satisfies it.

    Returns False when unsure: suppressing wrongly silences a real block, while
    failing to suppress only restores the previous behaviour for that constraint.
    """
    if node is None or _depth > 12:
        return False
    name = type(node).__name__
    if name == "Not":
        inner = getattr(node, "operand", None)
        return type(inner).__name__ in ("Called", "CalledWith")
    if name in ("Before", "CalledNTimes"):
        return True
    for attr in ("operand", "left", "right", "antecedent", "consequent", "body"):
        child = getattr(node, attr, None)
        if child is not None and _is_irrecoverable(child, _depth + 1):
            return True
    for attr in ("branches", "operands", "children", "conjuncts", "disjuncts"):
        for child in (getattr(node, attr, None) or []):
            if _is_irrecoverable(child, _depth + 1):
                return True
    return False

class ConstraintEnforcer:
    """Stateful FOLTL runtime enforcer, framework-agnostic.

    Mirrors the behaviour of
    :class:`agentltl.integrations.langchain.constrained_agent.ConstraintEnforcementMiddleware`
    but exposes a plain ``check()`` decision instead of wrapping a framework's
    tool-call handler, so a hand-written agent loop can use it directly.
    """

    def __init__(
        self,
        constraints: Optional[List[Any]] = None,
        constraint_severities: Optional[Dict[str, ConstraintSeverity]] = None,
        default_severity: ConstraintSeverity = ConstraintSeverity.HARD_STOP,
        max_soft_attempts: int = 3,
        soft_block_mode: str = "cumulative",
        max_consecutive_soft_attempts: Optional[int] = None,
        nudge_max: int = 1,
        max_termination_nudges: int = 0,
    ) -> None:
        self._constraints: List[Any] = list(constraints or [])
        self._severities: Dict[str, ConstraintSeverity] = dict(constraint_severities or {})
        self._default_severity = default_severity
        self._max_soft_attempts = max_soft_attempts
        self._soft_block_mode: SoftBlockMode = (
            soft_block_mode
            if isinstance(soft_block_mode, SoftBlockMode)
            else SoftBlockMode(soft_block_mode)
        )
        self._max_consecutive = (
            max_consecutive_soft_attempts
            if max_consecutive_soft_attempts is not None
            else max_soft_attempts
        )
        # How many violated constraints one blocked call may report. A single call
        # can violate several at once (a POST with three wrong fields), and telling
        # the model one at a time costs a round trip per field. Capped because the
        # opposite failure is real too: an agent handed a wall of blocks stops
        # treating them as actionable.
        #
        # DEFAULT 1, deliberately: this is a library, so its default must reproduce
        # the behaviour it had before this parameter existed -- one violation per
        # blocked call. Callers that want the batched form opt in (the harness
        # passes 3 via QWEN_BM_NUDGE_MAX), which also keeps it an experiment knob
        # rather than a silent change to every existing consumer.
        self._nudge_max = max(1, int(nudge_max))
        # How many times the agent may be sent back when it tries to FINISH with a
        # liveness obligation unmet. 0 is off, and off is the default so a caller
        # that never sets it gets byte-identical behaviour. See check_termination.
        self._max_termination_nudges = max(0, int(max_termination_nudges))
        self.reset()

    # ── Public API ────────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Reset all mutable run state. Call before each new run (NOT between
        turns of one multi-turn session — constraints span the whole session)."""
        self._completed_tool_calls: List[Dict[str, Any]] = []
        self._soft_block_counts: Dict[str, int] = {}
        self._consecutive_soft_block_counts: Dict[str, int] = {}
        self._soft_blocked_calls: List[Dict[str, Any]] = []
        self._constraint_violations: List[Dict[str, Any]] = []
        self._termination_nudges = 0
        self._termination_nudged_names: List[str] = []
        self._constraint_checks: int = 0
        # how many refusals marginal causation suppressed: the constraint was
        # ALREADY violated by the prefix, so this call is not its cause
        self._already_violated: int = 0
        self._run_status: str = "completed"
        self._stopped_by: Optional[str] = None
        # ── BLOCK_AND_WARN state ──
        # Insistence pointer: the most recent BLOCK_AND_WARN-blocked call. The
        # model may override it by re-issuing the byte-identical call in a LATER
        # generation (see begin_generation / check).
        self._block_and_warn_counts: Dict[str, int] = {}
        self._block_and_warn_overrides: List[Dict[str, Any]] = []
        self._last_blocked_call: Optional[Dict[str, Any]] = None
        self._current_generation: int = 0
        # Constraints the model has OVERRIDDEN (by the verbatim repeat). An override
        # is a decision about the CONSTRAINT, not about one call: once the agent has
        # insisted, refusing its next call for the very same constraint is re-asking
        # a question it already answered, and costs a model turn each time. Only
        # BLOCK_AND_WARN constraints can enter this set -- it is the one mode with an
        # override. The constraint is still compiled, surfaced and SCORED; it just
        # stops intercepting.
        self._overridden_constraints: set = set()
        self._override_dismissed_skips: int = 0
        # ── PERSISTENT_BLOCK state ──
        # Like BLOCK_AND_WARN but with no override: the call is blocked every time.
        self._persistent_block_counts: Dict[str, int] = {}

    def set_constraints(
        self,
        constraints: List[Any],
        constraint_severities: Optional[Dict[str, ConstraintSeverity]] = None,
    ) -> None:
        self._constraints = list(constraints)
        if constraint_severities is not None:
            self._severities = dict(constraint_severities)

    @property
    def has_constraints(self) -> bool:
        return bool(self._constraints)

    def begin_generation(self) -> None:
        """Mark the start of a new LLM generation (one model completion).

        Drives the BLOCK_AND_WARN insistence pointer: a call blocked in
        generation *G* may be overridden only by a byte-identical re-issue in a
        *later* generation, so parallel duplicates within the same completion do
        NOT qualify as an override. The native backend calls this once per chat
        completion, before iterating that completion's tool calls.
        """
        self._current_generation += 1

    @staticmethod
    def _canonical_args(args: Any) -> Any:
        """Recursively canonicalise tool arguments for byte-identical comparison.

        Sorts dict keys; recurses into lists/tuples; leaves scalars alone.
        Used for the BLOCK_AND_WARN insistence-pointer equality check.
        """
        if isinstance(args, dict):
            return {k: ConstraintEnforcer._canonical_args(args[k]) for k in sorted(args.keys())}
        if isinstance(args, (list, tuple)):
            return [ConstraintEnforcer._canonical_args(v) for v in args]
        return args

    def check(self, tool_name: str, tool_args: Dict[str, Any], step_number: int) -> Decision:
        """Evaluate constraints against the prospective call.

        Returns ``"allow"`` if the call may proceed, or ``("soft_block", feedback)``
        if it must be blocked but the run continues. Raises
        :class:`ConstraintViolationError` on HARD_STOP or soft-block escalation.
        """
        # BLOCK_AND_WARN insistence override: if the model is re-issuing the
        # byte-identical call that was just blocked (in a LATER generation —
        # parallel duplicates within the same generation don't qualify), let it
        # through WITHOUT re-evaluating constraints (otherwise BLOCK_AND_WARN
        # would simply re-fire).
        if self._last_blocked_call is not None:
            canonical = self._canonical_args(tool_args)
            if (
                self._last_blocked_call["tool_name"] == tool_name
                and self._last_blocked_call["tool_args_canonical"] == canonical
                and self._last_blocked_call["set_in_generation"] < self._current_generation
            ):
                name = self._last_blocked_call["constraint_name"]
                # The warning named every constraint it listed, so insisting
                # overrides all of them, not only the one that decided the block.
                self._overridden_constraints.update(
                    self._last_blocked_call.get("constraint_names") or [name])
                self._block_and_warn_overrides.append({
                    "step": step_number,
                    "tool_name": tool_name,
                    "tool_args": tool_args,
                    "constraint_name": name,
                    "blocked_at_step": self._last_blocked_call["step_number"],
                })
                for entry in reversed(self._soft_blocked_calls):
                    if (
                        entry.get("mode") == "block_and_warn"
                        and entry.get("tool_name") == tool_name
                        and entry.get("constraint_name") == name
                        and not entry.get("overridden_next_step")
                    ):
                        entry["overridden_next_step"] = True
                        break
                logger.info(
                    "[CONSTRAINT BLOCK_AND_WARN override] model insisted on '%s' "
                    "(constraint '%s') — executing.", tool_name, name,
                )
                self._last_blocked_call = None
                return "allow"

        violations = self._evaluate_constraints(tool_name, tool_args, step_number)

        # The FIRST non-tolerated violation decides the outcome of this call, exactly
        # as before. What is new is that the other violations of the SAME severity
        # ride along as additional advice (up to nudge_max), so a POST with three
        # wrong fields is not rejected three times in a row over three round trips.
        decided = None
        for v in violations:
            severity = ConstraintSeverity(v.severity)
            if severity == ConstraintSeverity.TOLERATE:
                logger.warning(
                    "[CONSTRAINT TOLERATE] %s violated by '%s' at step %d: %s",
                    v.constraint_name, tool_name, step_number, v.detail,
                )
                self._constraint_violations.append(self._violation_to_dict(v))
                continue
            decided = (severity, v)
            break

        if decided is not None:
            severity, v = decided

            if severity == ConstraintSeverity.HARD_STOP:
                self._run_status = "stopped"
                self._stopped_by = v.constraint_name
                self._constraint_violations.append(self._violation_to_dict(v))
                raise ConstraintViolationError(
                    constraint_name=v.constraint_name,
                    tool_name=tool_name,
                    tool_args=tool_args,
                    detail=v.detail,
                    violation_type="HARD_STOP",
                )

            extra = sorted(
                (o for o in violations
                 if o is not v and ConstraintSeverity(o.severity) == severity),
                key=self._nudge_rank,
            )[: max(0, self._nudge_max - 1)]

            if severity == ConstraintSeverity.SOFT_BLOCK:
                return self._handle_soft_block(
                    v, tool_name, tool_args, step_number, extra)
            if severity == ConstraintSeverity.BLOCK_AND_WARN:
                return self._handle_block_and_warn(
                    v, tool_name, tool_args, step_number, extra)
            if severity == ConstraintSeverity.PERSISTENT_BLOCK:
                return self._handle_persistent_block(
                    v, tool_name, tool_args, step_number, extra)

        # No blocking violation — allow. Reset consecutive counters on success.
        if self._soft_block_mode in (SoftBlockMode.CONSECUTIVE, SoftBlockMode.HYBRID):
            self._consecutive_soft_block_counts.clear()
        # This allowed call was not the insistence-override target, so the model
        # chose to do something else first — invalidate the pointer to honour the
        # "the very next call must be identical" guarantee in the warning.
        if self._last_blocked_call is not None:
            self._last_blocked_call = None
        return "allow"

    def record_completed(
        self, tool_name: str, tool_args: Dict[str, Any], tool_id: str, result: str
    ) -> None:
        """Record a successfully-executed call so it joins the prospective trace
        evaluated for subsequent calls."""
        self._completed_tool_calls.append(
            {"tool_name": tool_name, "arguments": tool_args, "id": tool_id, "result": result}
        )

    def get_constraint_status(self) -> Dict[str, Any]:
        """Same shape as the smolagents / langchain backends."""
        return {
            "status": self._run_status,
            "stopped_by": self._stopped_by,
            "violations": list(self._constraint_violations),
            "constraint_checks": self._constraint_checks,
            "already_violated_skips": self._already_violated,
            "completed_trace": list(self._completed_tool_calls),
            "soft_blocked_calls": list(self._soft_blocked_calls),
            "soft_block_counts": dict(self._soft_block_counts),
            "soft_block_mode": self._soft_block_mode.value,
            "consecutive_soft_block_counts": dict(self._consecutive_soft_block_counts),
            # Recorded so the termination class can be scored on its OWN W/L rather
            # than inferred from a net that also moves for other reasons.
            "termination_nudges": self._termination_nudges,
            "termination_nudged_names": list(self._termination_nudged_names),
            "block_and_warn_counts": dict(self._block_and_warn_counts),
            "block_and_warn_overrides": list(self._block_and_warn_overrides),
            "block_and_warn_override_count": len(self._block_and_warn_overrides),
            "overridden_constraints": sorted(self._overridden_constraints),
            "override_dismissed_skips": self._override_dismissed_skips,
            "persistent_block_counts": dict(self._persistent_block_counts),
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    def check_termination(self) -> Optional[str]:
        """The agent is about to FINISH. Is a liveness obligation still unmet?

        `Called(x)` is a LIVENESS property: no finite prefix falsifies it, because
        the call might still come. That is why AgentLTL classifies it
        `RuntimeSafety.UNSAFE` and why it has never been blockable -- mid-episode,
        "you have not called x" is not yet a violation. **At termination it is.**
        The agent has declared the prefix final, so the obligation is decidable
        exactly here and nowhere earlier.

        Which is worth doing because this class is the informative one. Failures per
        episode on stored baseline traces, partitioned by whether that instance's own
        baseline was correct:

            wb    liveness  0.18 correct / 1.12 wrong = 6.31x   (what blocks: 2.39x)
            bfcl  liveness  0.36 correct / 0.91 wrong = 2.50x   (what blocks: 1.61x)

        and it accounts for 52% of wb's and 35% of bfcl's wrong episodes -- errors
        whose constraint the spec already holds and no mode could reach.

        Three things make this safe where mid-episode blocking is not:

        * **It costs a TURN, not an ACTION.** A blocked call takes away something the
          agent was going to do; being sent back to finish takes a round trip. Even at
          an equal false-alarm rate that is the better trade.
        * **`partial_trace=False`.** Everywhere else the enforcer evaluates on a
          growing prefix with trigger semantics, because a pending obligation must not
          read as violated. Here the prefix IS the trace, so the ordinary semantics
          are the correct ones.
        * **It is BOUNDED.** After `max_termination_nudges` the agent finishes whatever
          it has. Unbounded, an agent that cannot satisfy the obligation -- because the
          tool is not in its staged toolset, or because we are simply wrong -- would
          loop at the exit, which is the block storm of the mid-episode path relocated
          rather than avoided.

        Only constraints carrying `applies_to_final_answer` are consulted, so this is
        inert unless the caller opts specific constraints in.

        Returns the message to hand back, or None to let the episode end.
        """
        if self._max_termination_nudges <= 0:
            return None
        if self._termination_nudges >= self._max_termination_nudges:
            return None
        pending = [c for c in self._constraints
                   if getattr(c, "applies_to_final_answer", False)]
        if not pending:
            return None

        from agentltl import verify_trace  # lazy import -- avoids circular deps

        metrics = {"tool_calls": list(self._completed_tool_calls)}
        unmet: List[Any] = []
        for constraint in pending:
            # NOT partial_trace: the prefix is final, which is the whole point.
            result = verify_trace(metrics, [constraint], partial_trace=False)
            if result.get("compliance_label") in ("FULL", "N/A"):
                continue
            per_c = (result.get("constraints") or [{}])[0]
            unmet.append((constraint, per_c))
        if not unmet:
            return None

        self._termination_nudges += 1
        lines = []
        for constraint, per_c in unmet[:self._nudge_max]:
            name = getattr(constraint, "name", "?")
            self._termination_nudged_names.append(str(name))
            self._constraint_violations.append({
                "constraint_name": str(name),
                "severity": "termination_nudge",
                "step_number": -1,
                "tool_name": None,
                "tool_args": {},
                "detail": str(per_c.get("detail") or ""),
            })
            # Name the obligation and what to do about it. An unactionable message is
            # a message the agent gives up on, which is how one WorkBench episode ate
            # five blocks and wrote nothing.
            repair = str(per_c.get("repair") or "").strip()
            desc = str(per_c.get("description") or "").strip()
            why = repair or desc or str(per_c.get("detail") or "").strip()
            lines.append("  - %s%s" % (name, (": " + why) if why else ""))
        more = len(unmet) - len(lines)
        if more > 0:
            lines.append("  - (and %d more)" % more)
        return (
            "Do not finish yet. The procedure for this task is not complete -- "
            "the following required step(s) have not been carried out:\n"
            + "\n".join(lines)
            + "\n\nCarry them out now, then give your final answer. If you believe a "
              "step is genuinely not applicable here, say so explicitly and finish."
        )

    @property
    def termination_nudges(self) -> int:
        """How many times the agent was sent back at the exit."""
        return self._termination_nudges

    @property
    def termination_nudged_names(self) -> List[str]:
        """Which obligations it was sent back for -- recorded so the class can be
        scored on its own W/L rather than inferred from a net."""
        return list(self._termination_nudged_names)

    def _evaluate_constraints(
        self, tool_name: str, tool_args: Dict[str, Any], step_number: int
    ) -> List[ConstraintViolation]:
        """Build a prospective trace (completed + candidate) and evaluate each
        constraint with ``verify_trace(partial_trace=True)``."""
        if not self._constraints:
            return []

        from agentltl import verify_trace  # lazy import — avoids circular deps

        completed_calls = list(self._completed_tool_calls)
        prospective_calls = completed_calls + [
            {"tool_name": tool_name, "arguments": tool_args}
        ]
        metrics = {"tool_calls": prospective_calls}
        prefix_metrics = {"tool_calls": completed_calls}

        violations: List[ConstraintViolation] = []
        self._constraint_checks += len(self._constraints)

        for constraint in self._constraints:
            # An overridden BLOCK_AND_WARN constraint stays overridden for the rest
            # of the episode: the agent was warned, insisted, and the call ran.
            if (
                constraint.name in self._overridden_constraints
                and self._severities.get(constraint.name, self._default_severity)
                == ConstraintSeverity.BLOCK_AND_WARN
            ):
                self._override_dismissed_skips += 1
                continue
            result = verify_trace(metrics, [constraint], partial_trace=True)
            if result.get("compliance_label") not in ("FULL", "N/A"):
                # MARGINAL CAUSATION. Refuse a call only for what IT newly breaks.
                #
                # A safety property that is already irrecoverably violated --
                # `Not(Called(echo))` once echo has run -- stays false for the rest
                # of the episode, so evaluating it on `completed + candidate` failed
                # for EVERY later call, whatever tool it was:
                #
                #     echo  BLOCKED  NOT("echo" was called (call #5).)
                #     cat   BLOCKED  NOT("echo" was called (call #5).)
                #     wc    BLOCKED  NOT("echo" was called (call #5).)
                #
                # `cat` and `wc` are refused for something `echo` did, by a
                # constraint that does not name them, and the agent is walled off
                # from its whole toolset. Repeats were 54% of run 19's blocks and
                # 59% of run 12's; on wb, 42 of 46 enforcement deaths are an agent
                # looping on a refusal it cannot satisfy.
                #
                # Worse in `block_and_warn`, the mode that wins: its verbatim-repeat
                # escape hatch lets the offending call THROUGH, permanently
                # falsifying the constraint, so the escape hatch converted one false
                # alarm into a block storm. Other-tool repeats are 31% of its blocks
                # against 0.1-2.9% of persistent_block's.
                #
                # If the prefix ALONE already violates it, this call is not the
                # cause and refusing it repairs nothing.
                # Only for an IRRECOVERABLE violation. A constraint the prefix
                # fails is not automatically "already broken": an unmet OBLIGATION
                # (`CalledWith`) reads as failing until something satisfies it, and
                # `called_with_like` is ANY-call, so the current call is precisely
                # the chance to meet it. Suppressing those would retire mab's
                # winning machinery -- a second wrong POST would stop being
                # redirected, which is 307W/8L of `bind`. Only a violated
                # PROHIBITION or a breached ordering/cap is permanent.
                if completed_calls and _is_irrecoverable(constraint.formula):
                    prior = verify_trace(prefix_metrics, [constraint],
                                         partial_trace=True)
                    if prior.get("compliance_label") not in ("FULL", "N/A"):
                        self._already_violated += 1
                        continue
                severity = self._severities.get(constraint.name, self._default_severity)
                per_c = result.get("constraints", [{}])[0]
                detail = per_c.get("detail") or per_c.get("reason") or "constraint violated"
                violations.append(
                    ConstraintViolation(
                        constraint_name=constraint.name,
                        severity=severity.value,
                        step_number=step_number,
                        tool_name=tool_name,
                        tool_args=tool_args,
                        detail=str(detail),
                        # Previously dropped here: the spec authors a `rationale`
                        # (-> description) and now a `repair`, both of which reach
                        # ConstraintResult and were then thrown away one line above
                        # this, so the agent only ever saw `detail`.
                        description=str(per_c.get("description") or ""),
                        repair=str(per_c.get("repair") or ""),
                    )
                )
        return violations

    # Which kind of mistake to lead with when a call violates several constraints
    # at once. Keyed on the constraint-name prefix ("bind::records_bp_value"), so it
    # works for both the obligation names and the older layer names, and falls back
    # to the middle of the range for anything unrecognised.
    _NUDGE_PRIORITY = {
        "bind": 0, "abstain": 1, "source": 2, "order": 3, "do": 4, "cover": 5,
        "L2": 0, "L5": 1, "L4": 2, "L3": 3, "L1": 4, "L6": 0,
    }

    @classmethod
    def _nudge_rank(cls, v: ConstraintViolation) -> tuple:
        prefix = str(v.constraint_name).split("::", 1)[0]
        # A violation carrying an actionable repair outranks one that only has a
        # mechanical detail: it is the one the model can do something about.
        return (0 if v.advice() else 1, cls._NUDGE_PRIORITY.get(prefix, 3))

    def _compose(self, tag: str, v: ConstraintViolation, tool_name: str,
                 closing: str, extra: List[ConstraintViolation]) -> str:
        """Build the agent-facing feedback.

        With no authored text and no extra violations this is byte-identical to the
        message this engine produced before `repair` existed -- that equality is the
        backwards-compatibility contract, and it is pinned by a test.
        """
        lines = [
            f"[CONSTRAINT VIOLATION — {tag}]",
            f"Constraint '{v.constraint_name}' was violated by tool call '{tool_name}'.",
            "The tool was NOT executed.",
        ]
        advice = v.advice()
        if advice:
            lines.append(f"To comply: {advice}")
        lines.append(f"Detail: {v.detail}")
        if extra:
            lines.append(
                f"This call also violates {len(extra)} other constraint(s); "
                "fixing them together avoids another rejection:")
            for i, other in enumerate(extra, 1):
                # Advice ALONE when there is any: the evaluator's detail embeds the
                # whole offending payload, so repeating it per violation buries the
                # very instructions this list exists to deliver. The primary
                # violation above keeps its full untruncated detail, and that is
                # what preserves byte-compatibility with the pre-`repair` message.
                lines.append(f"  {i}. {other.advice() or _clip(other.detail)}")
        lines.append(closing)
        return "\n".join(lines)

    def _handle_soft_block(
        self, v: ConstraintViolation, tool_name: str, tool_args: Dict[str, Any],
        step_number: int, extra: Optional[List[ConstraintViolation]] = None
    ) -> Tuple[str, str]:
        name = v.constraint_name
        self._soft_block_counts[name] = self._soft_block_counts.get(name, 0) + 1
        self._consecutive_soft_block_counts[name] = (
            self._consecutive_soft_block_counts.get(name, 0) + 1
        )
        total = self._soft_block_counts[name]
        consec = self._consecutive_soft_block_counts[name]

        self._soft_blocked_calls.append(
            {
                "step": step_number,
                "constraint_name": name,
                "tool_name": tool_name,
                "tool_args": tool_args,
                "detail": v.detail,
            }
        )
        self._constraint_violations.append(self._violation_to_dict(v))

        escalate = False
        threshold_str = ""
        if self._soft_block_mode == SoftBlockMode.CUMULATIVE:
            if total >= self._max_soft_attempts:
                escalate, threshold_str = True, f"total {total}/{self._max_soft_attempts}"
        elif self._soft_block_mode == SoftBlockMode.CONSECUTIVE:
            if consec >= self._max_consecutive:
                escalate, threshold_str = True, f"consecutive {consec}/{self._max_consecutive}"
        elif self._soft_block_mode == SoftBlockMode.HYBRID:
            if consec >= self._max_consecutive:
                escalate, threshold_str = True, f"consecutive {consec}/{self._max_consecutive}"
            elif total >= self._max_soft_attempts:
                escalate, threshold_str = True, f"total {total}/{self._max_soft_attempts}"

        if escalate:
            self._run_status = "stopped"
            self._stopped_by = name
            raise ConstraintViolationError(
                constraint_name=name,
                tool_name=tool_name,
                tool_args=tool_args,
                detail=v.detail,
                violation_type="SOFT_BLOCK_ESCALATION",
                soft_block_mode=self._soft_block_mode.value,
                threshold_str=threshold_str,
            )

        feedback = self._compose(
            "SOFT_BLOCK", v, tool_name,
            f"Attempt {total}/{self._max_soft_attempts} "
            f"({self._soft_block_mode.value} mode). "
            f"Please choose a different action to comply with this constraint.",
            extra or [])
        logger.warning(
            "[CONSTRAINT SOFT_BLOCK] %s violated by '%s' at step %d (attempt %d/%d): %s",
            name, tool_name, step_number, total, self._max_soft_attempts, v.detail,
        )
        return ("soft_block", feedback)

    def _handle_block_and_warn(
        self, v: ConstraintViolation, tool_name: str, tool_args: Dict[str, Any],
        step_number: int, extra: Optional[List[ConstraintViolation]] = None
    ) -> Tuple[str, str]:
        """Block the call and warn, but NEVER escalate. The model may override by
        re-issuing the byte-identical call in a later generation (see check)."""
        name = v.constraint_name
        self._block_and_warn_counts[name] = self._block_and_warn_counts.get(name, 0) + 1
        self._last_blocked_call = {
            "tool_name": tool_name,
            "tool_args_canonical": self._canonical_args(tool_args),
            "constraint_name": name,
            "constraint_names": [name] + [o.constraint_name for o in (extra or [])],
            "step_number": step_number,
            "set_in_generation": self._current_generation,
        }
        self._soft_blocked_calls.append(
            {
                "step": step_number,
                "constraint_name": name,
                "tool_name": tool_name,
                "tool_args": tool_args,
                "detail": v.detail,
                "mode": "block_and_warn",
                "overridden_next_step": False,
            }
        )
        self._constraint_violations.append(self._violation_to_dict(v))

        feedback = self._compose(
            "BLOCK_AND_WARN", v, tool_name,
            "This is a warning, not a hard block. If you are sure this call is "
            "necessary, you may override it by re-issuing the EXACT same call "
            "(same tool name and same arguments) as your very next action; "
            "otherwise choose a different action to comply with the constraint.",
            extra or [])
        logger.warning(
            "[CONSTRAINT BLOCK_AND_WARN] %s violated by '%s' at step %d: %s "
            "(model may override by repeating the exact call).",
            name, tool_name, step_number, v.detail,
        )
        return ("block_and_warn", feedback)

    def _handle_persistent_block(
        self, v: ConstraintViolation, tool_name: str, tool_args: Dict[str, Any],
        step_number: int, extra: Optional[List[ConstraintViolation]] = None
    ) -> Tuple[str, str]:
        """Block the call and warn, never escalate, and NEVER allow an override. Unlike
        BLOCK_AND_WARN this sets no insistence pointer, so re-issuing the identical call
        is blocked again every time."""
        name = v.constraint_name
        self._persistent_block_counts[name] = self._persistent_block_counts.get(name, 0) + 1
        self._soft_blocked_calls.append(
            {
                "step": step_number,
                "constraint_name": name,
                "tool_name": tool_name,
                "tool_args": tool_args,
                "detail": v.detail,
                "mode": "persistent_block",
            }
        )
        self._constraint_violations.append(self._violation_to_dict(v))

        feedback = self._compose(
            "PERSISTENT_BLOCK", v, tool_name,
            "This block cannot be overridden: repeating the exact same call will "
            "not execute it. You must choose a different action to comply with the "
            "constraint.",
            extra or [])
        logger.warning(
            "[CONSTRAINT PERSISTENT_BLOCK] %s violated by '%s' at step %d: %s "
            "(block cannot be overridden).",
            name, tool_name, step_number, v.detail,
        )
        return ("persistent_block", feedback)

    @staticmethod
    def _violation_to_dict(v: ConstraintViolation) -> Dict[str, Any]:
        return {
            "constraint_name": v.constraint_name,
            "severity": v.severity,
            "step_number": v.step_number,
            "tool_name": v.tool_name,
            "tool_args": v.tool_args,
            "detail": v.detail,
            # Kept in the record so post-hoc analysis can tell whether the agent was
            # actually given something actionable when this call was blocked, or only
            # a mechanical mismatch string.
            "repair": v.repair,
        }
