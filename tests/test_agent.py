from bioagent.agent import ANSWER_SCHEMA, Agent
from bioagent.llm import LLMError

from .conftest import ScriptedLLM, answer, say, tool_call


def lit_claim(doc_id):
    return [{"statement": "Daily aspirin reduced colorectal cancer incidence.", "source": "literature",
             "doc_ids": [doc_id]}]


def test_check_failure_triggers_a_revision(toolbox):
    llm = ScriptedLLM([
        tool_call("search_literature", query="aspirin colorectal cancer", k=1),
        say(),
        answer(verdict="supported", claims=lit_claim("999")),  # cites a doc it never retrieved
        say("revising"),
        answer(verdict="supported", claims=lit_claim("101")),
    ])
    run = Agent(llm, toolbox).run("Does aspirin reduce colorectal cancer?")
    assert len(run.drafts) == 2
    assert run.drafts[0].failures and not run.drafts[1].failures
    assert run.final["claims"][0]["doc_ids"] == ["101"]
    feedback = llm.sent[3]["messages"][-1]["content"]
    assert "999" in feedback and "Revise" in feedback
    assert llm.sent[2]["schema"] == ANSWER_SCHEMA and llm.sent[0]["tools"]


def test_no_revise_keeps_first_draft(toolbox):
    llm = ScriptedLLM([say(), answer(verdict="supported", claims=lit_claim("999"))])
    run = Agent(llm, toolbox, revise=False).run("q")
    assert len(run.drafts) == 1 and run.drafts[0].failures


def test_revisions_are_capped(toolbox):
    bad = answer(claims=lit_claim("999"))
    llm = ScriptedLLM([say(), bad, say(), bad, say(), bad])
    run = Agent(llm, toolbox, max_revisions=2).run("q")
    assert len(run.drafts) == 3 and run.drafts[-1].failures


def test_tool_loop_is_capped(toolbox):
    calls = [tool_call("regimen_risk", drugs=["Aspirin", "Omeprazole"]) for _ in range(3)]
    llm = ScriptedLLM([*calls, answer()])
    run = Agent(llm, toolbox, max_steps=3).run("q")
    assert len(run.evidence.calls) == 3 and len(run.drafts) == 1


def test_invalid_json_twice_falls_back_to_insufficient(toolbox):
    junk = {"role": "assistant", "content": "{not json", "tool_calls": []}
    run = Agent(ScriptedLLM([say(), junk, junk]), toolbox).run("q")
    assert run.final["verdict"] == "insufficient_evidence"


def test_llm_error_is_recorded_not_raised(toolbox):
    class Down:
        name = "down"

        def chat(self, *a, **k):
            raise LLMError("cannot reach Ollama")

    run = Agent(Down(), toolbox).run("q")
    assert "Ollama" in run.error and run.final["verdict"] == "insufficient_evidence"


def test_tool_results_are_sent_back_with_tool_name(toolbox):
    llm = ScriptedLLM([tool_call("find_interaction_path", drug_a="Aspirin", drug_b="Omeprazole"), say(),
                       answer(path=["Aspirin", "PTGS2", "HUB1", "ABCB1", "Omeprazole"])])
    run = Agent(llm, toolbox).run("q")
    tool_msg = llm.sent[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_name"] == "find_interaction_path"
    assert not run.drafts[0].failures


def test_judge_failures_are_reported_but_do_not_trigger_revision(toolbox):
    import json as _json
    judge = ScriptedLLM([{"role": "assistant", "tool_calls": [],
                          "content": _json.dumps({"backs_statement": "no", "reason": "name differs"})}])
    llm = ScriptedLLM([tool_call("search_literature", query="aspirin colorectal cancer", k=1), say(),
                       answer(verdict="supported", claims=lit_claim("101"))])
    run = Agent(llm, toolbox, judge=judge).run("q")
    assert len(run.drafts) == 1
    assert run.drafts[0].failures and not run.drafts[0].blocking


def test_claim_verdict_without_papers_is_read_as_yes_no(toolbox):
    llm = ScriptedLLM([tool_call("regimen_risk", drugs=["Aspirin", "Omeprazole"], side_effect="hypotension"),
                       say(), answer(verdict="supported", pairs=[["Aspirin", "Omeprazole"]])])
    run = Agent(llm, toolbox).run("Is hypotension recorded for Aspirin and Omeprazole?")
    assert run.final["verdict"] == "yes" and not run.drafts[0].failures


def test_claim_verdict_with_papers_is_kept(toolbox):
    llm = ScriptedLLM([tool_call("search_literature", query="aspirin colorectal cancer", k=1), say(),
                       answer(verdict="contradicted", claims=lit_claim("101"))])
    assert Agent(llm, toolbox).run("q").final["verdict"] == "contradicted"
