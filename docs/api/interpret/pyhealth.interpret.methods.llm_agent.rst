pyhealth.interpret.methods.llm_agent
====================================

Overview
--------

:class:`~pyhealth.interpret.methods.LLMAgentInterpreter` implements a tool-using
LLM agent attribution method following the :class:`~pyhealth.interpret.methods.BaseInterpreter`
interface. Given an :mod:`~pyhealth.autoimprove.utils.llm` backend callable,
the agent probes a trained PyHealth model through up to four tools
(``perturb_inputs``, ``read_gradients``, ``call_interpreter``, and sandboxed
``run_python``) and returns per-feature attribution tensors matching the input
value shapes.

Non-local third-party cloud LLM backends (:class:`~pyhealth.autoimprove.utils.llm.ClaudeLLM`,
:class:`~pyhealth.autoimprove.utils.llm.GeminiLLM`, non-loopback
:class:`~pyhealth.autoimprove.utils.llm.OpenAILLM`, and callables setting
``llm.is_third_party = True``) fail closed by default: when
``credentialed_data=None``, :class:`~pyhealth.interpret.methods.LLMAgentInterpreter`
raises :class:`PermissionError` unless the caller explicitly attests
``credentialed_data=False`` for synthetic or open data (and name/path detection
for known credentialed datasets such as MIMIC and eICU blocks cloud APIs even if
``credentialed_data=False``). Plain Python callables without
``is_third_party=True`` are treated as local in-process backends and are not
inspected for hidden outbound network requests, so callers wrapping a cloud SDK
in a custom function must set ``fn.is_third_party = True`` or avoid passing
credentialed clinical data. Identifier metadata (``patient_id``, ``visit_id``,
etc.) and labels are stripped before any prompt or sandbox context is built.

For a self-contained runnable example on synthetic planted-feature EHR data, see:
``examples/interpretability/llm_agent_interpret_synthetic.py``

API Reference
-------------

.. autoclass:: pyhealth.interpret.methods.LLMAgentInterpreter
    :members:
    :undoc-members:
    :show-inheritance:
    :member-order: bysource
