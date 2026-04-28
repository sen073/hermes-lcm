import json
from types import SimpleNamespace

import hermes_lcm.tools as tools


class DummyNode:
    def __init__(self, node_id, summary, depth=0, expand_hint="hint"):
        self.node_id = node_id
        self.summary = summary
        self.depth = depth
        self.expand_hint = expand_hint
        self.source_type = "messages"
        self.source_ids = []
        self.token_count = 10
        self.session_id = "test-session"


class DummyDag:
    def __init__(self, nodes):
        self._nodes = nodes

    def search(self, query, session_id=None, limit=5):
        return self._nodes[:limit]


def test_lcm_expand_query_no_hit_still_returns_scope_and_retrieval_path(monkeypatch):
    engine = SimpleNamespace(
        _session_id="test-session",
        _dag=DummyDag([]),
        _config=SimpleNamespace(expansion_model="", summary_model="", expansion_timeout_ms=1000),
    )

    monkeypatch.setattr(tools, "_search_vector_bridge", lambda query, scope, max_results: [])

    payload = json.loads(tools.lcm_expand_query({
        "prompt": "回忆 workflow 限制",
        "query": "workflow hall=constraints room=task-switch-guard",
    }, engine=engine))

    assert payload["scope"] == {"wing": "workflow", "hall": "constraints", "room": "task-switch-guard"}
    assert "retrieval_path" in payload
    assert payload["vector_matches"] == []


def test_lcm_expand_query_bridges_vector_matches_when_lcm_sparse(monkeypatch):
    engine = SimpleNamespace(
        _session_id="test-session",
        _dag=DummyDag([DummyNode(1, "session summary")]),
        _config=SimpleNamespace(expansion_model="", summary_model="mock-model", expansion_timeout_ms=1000),
    )

    monkeypatch.setattr(tools, "_collect_context_blocks_for_node", lambda engine, node, max_tokens: [{"type": "summary", "summary": node.summary}])
    monkeypatch.setattr(tools, "_synthesize_expansion_answer", lambda **kwargs: "bridged answer")
    monkeypatch.setattr(tools, "_search_vector_bridge", lambda query, scope, max_results: [{
        "type": "vector_memory",
        "memory_object_id": "mem_1",
        "summary": "constraint summary",
        "content": "constraint content",
        "score": 0.91,
        "source": "session_sync",
        "scope": {"wing": "workflow", "hall": "constraints", "room": "task-switch-guard"},
        "status": "active",
        "expires_at": None,
        "metadata": {},
    }])

    payload = json.loads(tools.lcm_expand_query({
        "prompt": "总结当前 workflow 约束",
        "query": "workflow guard",
        "wing": "workflow",
        "hall": "constraints",
        "room": "task-switch-guard",
    }, engine=engine))



def test_lcm_expand_query_prefers_scoped_vector_before_fallback_widen(monkeypatch):
    engine = SimpleNamespace(
        _session_id="test-session",
        _dag=DummyDag([]),
        _config=SimpleNamespace(expansion_model="", summary_model="mock-model", expansion_timeout_ms=1000),
    )

    monkeypatch.setattr(tools, "_collect_context_blocks_for_node", lambda engine, node, max_tokens: [{"type": "summary", "summary": node.summary}])
    monkeypatch.setattr(tools, "_synthesize_expansion_answer", lambda **kwargs: "scoped-first answer")

    calls = []

    def fake_vector_search(query, scope, max_results):
        calls.append({"query": query, "scope": dict(scope), "max_results": max_results})
        if scope == {"wing": "workflow", "hall": "constraints", "room": "task-switch-guard"}:
            return [{
                "type": "vector_memory",
                "memory_object_id": "mem_scoped",
                "summary": "scoped summary",
                "content": "scoped content",
                "score": 0.95,
                "source": "session_sync",
                "scope": scope,
                "status": "active",
                "expires_at": None,
                "metadata": {},
            }]
        return [{
            "type": "vector_memory",
            "memory_object_id": "mem_widened",
            "summary": "widened summary",
            "content": "widened content",
            "score": 0.6,
            "source": "session_sync",
            "scope": {"wing": None, "hall": None, "room": None},
            "status": "active",
            "expires_at": None,
            "metadata": {},
        }]

    monkeypatch.setattr(tools, "_search_vector_bridge", fake_vector_search)

    payload = json.loads(tools.lcm_expand_query({
        "prompt": "总结当前 workflow 约束",
        "query": "workflow hall=constraints room=task-switch-guard",
    }, engine=engine))

    assert payload["answer"] == "scoped-first answer"
    assert payload["retrieval_path"] == ["vector:memory_objects"]
    assert payload["vector_matches"][0]["memory_object_id"] == "mem_scoped"
    assert calls == [{
        "query": "workflow hall=constraints room=task-switch-guard",
        "scope": {"wing": "workflow", "hall": "constraints", "room": "task-switch-guard"},
        "max_results": 5,
    }]


def test_lcm_expand_query_supports_cross_session_session_search_fallback(monkeypatch):
    engine = SimpleNamespace(
        _session_id="test-session",
        _dag=DummyDag([]),
        _config=SimpleNamespace(expansion_model="", summary_model="mock-model", expansion_timeout_ms=1000),
    )

    monkeypatch.setattr(tools, "_search_vector_bridge", lambda query, scope, max_results: [])
    monkeypatch.setattr(tools, "_search_session_search_bridge", lambda prompt, query, max_results: [{
        "session_id": "session_42",
        "summary": "之前已经确认 workflow 约束不能被回滚",
        "source": "session_search",
        "when": "April 23, 2026",
    }])
    monkeypatch.setattr(tools, "_synthesize_expansion_answer", lambda **kwargs: "cross-session answer")

    payload = json.loads(tools.lcm_expand_query({
        "prompt": "回忆之前确认过的 workflow 约束",
        "query": "workflow task-switch-guard",
    }, engine=engine))

def test_lcm_expand_query_reports_selected_source_and_fallback_reason(monkeypatch):
    engine = SimpleNamespace(
        _session_id="test-session",
        _dag=DummyDag([]),
        _config=SimpleNamespace(expansion_model="", summary_model="mock-model", expansion_timeout_ms=1000),
    )

    monkeypatch.setattr(tools, "_search_vector_bridge", lambda query, scope, max_results: [])
    monkeypatch.setattr(tools, "_search_session_search_bridge", lambda prompt, query, max_results: [{
        "session_id": "session_99",
        "summary": "之前已经确认不要偏离主线",
        "source": "session_search",
        "when": "April 28, 2026",
    }])
    monkeypatch.setattr(tools, "_synthesize_expansion_answer", lambda **kwargs: "arbitrated answer")

    payload = json.loads(tools.lcm_expand_query({
        "prompt": "回忆之前关于主线约束的结论",
        "query": "主线 约束",
    }, engine=engine))

    assert payload["answer"] == "arbitrated answer"
    assert payload["selected_source"] == "session_search"
    assert payload["fallback_reason"] == "no_session_or_scoped_memory_hits"
    assert payload["scope_confidence"] == "medium"


def test_lcm_expand_query_prefers_session_dag_as_selected_source_when_present(monkeypatch):
    engine = SimpleNamespace(
        _session_id="test-session",
        _dag=DummyDag([DummyNode(7, "session summary")]),
        _config=SimpleNamespace(expansion_model="", summary_model="mock-model", expansion_timeout_ms=1000),
    )

    monkeypatch.setattr(tools, "_collect_context_blocks_for_node", lambda engine, node, max_tokens: [{"type": "summary", "summary": node.summary}])
    monkeypatch.setattr(tools, "_search_vector_bridge", lambda query, scope, max_results: [{
        "type": "vector_memory",
        "memory_object_id": "mem_7",
        "summary": "vector summary",
        "content": "vector content",
        "score": 0.73,
        "source": "session_sync",
        "scope": {"wing": "workflow", "hall": None, "room": None},
        "status": "active",
        "expires_at": None,
        "metadata": {},
    }])
    monkeypatch.setattr(tools, "_synthesize_expansion_answer", lambda **kwargs: "session-first answer")

    payload = json.loads(tools.lcm_expand_query({
        "prompt": "总结当前约束",
        "query": "workflow 限制",
    }, engine=engine))

def test_lcm_expand_query_returns_ranked_source_candidates_and_winner_reason(monkeypatch):
    engine = SimpleNamespace(
        _session_id="test-session",
        _dag=DummyDag([DummyNode(11, "session summary")]),
        _config=SimpleNamespace(expansion_model="", summary_model="mock-model", expansion_timeout_ms=1000),
    )

    monkeypatch.setattr(tools, "_collect_context_blocks_for_node", lambda engine, node, max_tokens: [{"type": "summary", "summary": node.summary}])
    monkeypatch.setattr(tools, "_search_vector_bridge", lambda query, scope, max_results: [{
        "type": "vector_memory",
        "memory_object_id": "mem_ranked",
        "summary": "vector summary",
        "content": "vector content",
        "score": 0.88,
        "source": "session_sync",
        "scope": {"wing": "workflow", "hall": "constraints", "room": None},
        "status": "active",
        "expires_at": None,
        "metadata": {},
    }])
    monkeypatch.setattr(tools, "_synthesize_expansion_answer", lambda **kwargs: "ranked answer")

    payload = json.loads(tools.lcm_expand_query({
        "prompt": "总结当前 workflow 约束",
        "query": "workflow hall=constraints",
    }, engine=engine))

    assert payload["answer"] == "ranked answer"
    assert payload["source_candidates"][0] == "lcm:session_dag"
    assert payload["source_candidates"][1] == "vector:memory_objects"
    assert payload["candidate_scores"]["lcm:session_dag"] > payload["candidate_scores"]["vector:memory_objects"]
    assert payload["winner_reason"] == "session_context_available_and_prioritized"




def test_lcm_expand_query_updates_engine_recall_continuity(monkeypatch):
    engine = SimpleNamespace(
        _session_id="test-session",
        _dag=DummyDag([DummyNode(21, "session summary")]),
        _config=SimpleNamespace(expansion_model="", summary_model="mock-model", expansion_timeout_ms=1000),
        _last_recall_arbitration=None,
    )

    monkeypatch.setattr(tools, "_collect_context_blocks_for_node", lambda engine, node, max_tokens: [{"type": "summary", "summary": node.summary}])
    monkeypatch.setattr(tools, "_search_vector_bridge", lambda query, scope, max_results: [{
        "type": "vector_memory",
        "memory_object_id": "mem_continuity",
        "summary": "continuity summary",
        "content": "continuity content",
        "score": 0.77,
        "source": "session_sync",
        "scope": {"wing": "workflow", "hall": "constraints", "room": None},
        "status": "active",
        "expires_at": None,
        "metadata": {},
    }])
    monkeypatch.setattr(tools, "_synthesize_expansion_answer", lambda **kwargs: "continuity answer")

    payload = json.loads(tools.lcm_expand_query({
        "prompt": "总结当前 workflow 约束",
        "query": "workflow hall=constraints",
    }, engine=engine))

    recall = engine._last_recall_arbitration
    assert payload["answer"] == "continuity answer"
    assert recall is not None
    assert recall["selected_source"] == payload["selected_source"]
    assert recall["winner_reason"] == payload["winner_reason"]
    assert recall["source_candidates"] == payload["source_candidates"]

