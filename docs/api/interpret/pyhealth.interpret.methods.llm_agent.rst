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
:class:`~pyhealth.autoimprove.utils.llm.GeminiLLM`,
:class:`~pyhealth.autoimprove.utils.llm.OpenAILLM` with a remote or unknown endpoint, and callables setting
``llm.is_third_party = True``) fail closed by default: when
``credentialed_data=None``, :class:`~pyhealth.interpret.methods.LLMAgentInterpreter`
raises :class:`PermissionError` unless the caller explicitly attests
``credentialed_data=False`` for synthetic or open data (and name/path detection
for known credentialed datasets such as MIMIC and eICU blocks cloud APIs even if
``credentialed_data=False``).

The privacy guard checks known providers through bound methods and
``functools.partial`` wrappers. It treats an ``OpenAILLM`` endpoint as local
only when the client's ``base_url`` identifies a loopback host. Mark custom
cloud callables with ``is_third_party = True`` because the interpreter cannot
inspect arbitrary functions for remote calls.

Identifier metadata (``patient_id``, ``visit_id``,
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
