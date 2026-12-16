import pytest

from agent_orchestration import MemoryStore


def test_memory_survives_a_new_instance(db):
    MemoryStore(db).remember("The deploy window is Tuesday evening.", tags=("ops",))
    reopened = MemoryStore(db)
    assert reopened.count() == 1
    record = reopened.all()[0]
    assert record.text.startswith("The deploy window")
    assert record.tags == ("ops",)


def test_search_ranks_relevant_memory_first(db):
    memory = MemoryStore(db)
    memory.remember("Invoice dashboard: late-payment fee is 8 percent of the balance.")
    memory.remember("Warehouse scanners were replaced in March.")
    memory.remember("The invoice export runs nightly into the finance bucket.")
    hits = memory.search("invoice dashboard late-payment fee")
    assert hits[0].record.text.startswith("Invoice dashboard")
    assert all("scanners" not in h.record.text for h in hits)
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_search_returns_nothing_rather_than_guessing(db):
    memory = MemoryStore(db)
    memory.remember("Warehouse scanners were replaced in March.")
    assert memory.search("quarterly tax filing") == []
    assert memory.search("the and of") == []  # stopwords only


def test_search_limit_and_empty_memory(db):
    memory = MemoryStore(db)
    assert memory.search("anything") == []
    for i in range(5):
        memory.remember(f"Invoice note number {i} about invoice totals.")
    assert len(memory.search("invoice", limit=2)) == 2
    with pytest.raises(ValueError):
        memory.search("invoice", limit=0)


def test_empty_memory_is_rejected(db):
    with pytest.raises(ValueError):
        MemoryStore(db).remember("   ")
