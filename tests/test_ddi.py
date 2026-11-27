import pytest

from bioagent.ddi import UnknownEntity


def test_resolve_drug_exact_case_and_typo(graph):
    assert graph.resolve_drug("aspirin") == 1
    assert graph.resolve_drug("  ASPIRIN ") == 1
    assert graph.resolve_drug("Omeprazol") == 2  # one-letter typo
    assert graph.resolve_drug("CID3") == 3


def test_resolve_unknown_drug_raises_with_no_false_match(graph):
    with pytest.raises(UnknownEntity) as e:
        graph.resolve_drug("semaglutide")
    assert e.value.kind == "drug"


def test_side_effects_are_symmetric(graph):
    assert list(graph.side_effects(2, 1)) == list(graph.side_effects(1, 2))
    assert graph.has_side_effect(2, 1, [1])
    assert not graph.has_side_effect(1, 3, [1])
    assert len(graph.side_effects(1, 4)) == 0


def test_resolve_side_effect_and_unknown(graph):
    assert graph.resolve_side_effect("Hypotension") == [1]
    with pytest.raises(UnknownEntity):
        graph.resolve_side_effect("lycanthropy")


def test_shortest_path_shared_target_is_one_protein(graph):
    assert graph.shortest_protein_path(1, 3) == [10]


def test_shortest_path_through_interactome(graph):
    assert graph.shortest_protein_path(1, 2) == [10, 11, 20]
    assert graph.path_is_valid(1, 2, [10, 11, 20])


def test_no_path_without_targets_or_connection(graph):
    assert graph.shortest_protein_path(1, 5) is None  # Notargetol has no targets
    assert graph.shortest_protein_path(1, 4) is None  # LONE1 is isolated


def test_path_validity_rejects_missing_edge_and_wrong_endpoint(graph):
    assert not graph.path_is_valid(1, 2, [10, 20])  # PTGS2 - ABCB1 is not an interaction
    assert not graph.path_is_valid(1, 2, [11, 20])  # HUB1 is not an Aspirin target
    assert not graph.path_is_valid(1, 2, [])


def test_distinctive_ranks_rare_side_effects_first(graph):
    # nausea is on 3 of 4 pairs, hypotension on 2: hypotension is the sharper signal for (1, 2)
    assert [graph.se(s) for s in graph.distinctive(1, 2)] == ["hypotension", "nausea"]
    assert graph.se_frequency(0) == pytest.approx(0.75)
