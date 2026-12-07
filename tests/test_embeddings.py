"""Tests for embeddings and cosine similarity.

Tests marked `model` load the real Sentence Transformers model. The first run
downloads it (~90 MB). If it cannot be loaded (for example, no internet), those
tests are skipped instead of failing. Run only the fast tests with:
    pytest -m "not model"
"""

import math

import pytest

from app.embeddings import cosine_similarity, embed_query, embed_texts, get_model


# --- cosine similarity, computed by hand on tiny vectors ---

def test_identical_vectors_have_similarity_one():
    assert cosine_similarity([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_perpendicular_vectors_have_similarity_zero():
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)


def test_opposite_vectors_have_similarity_minus_one():
    assert cosine_similarity([1, 1], [-1, -1]) == pytest.approx(-1.0)


def test_similarity_ignores_vector_length():
    # Same direction, different length -> still identical meaning.
    assert cosine_similarity([1, 2], [10, 20]) == pytest.approx(1.0)


def test_zero_vector_gives_zero_similarity():
    assert cosine_similarity([0, 0], [1, 2]) == 0.0


def test_empty_list_needs_no_model():
    assert embed_texts([]) == []


# --- real model tests ---

@pytest.fixture(scope="module")
def model_available():
    try:
        get_model()
    except Exception as error:  # no internet, model not downloaded, ...
        pytest.skip(f"Embedding model not available: {error}")


@pytest.mark.model
def test_each_text_gets_a_384_number_vector(model_available):
    vectors = embed_texts(["first text", "second text"])
    assert len(vectors) == 2
    assert all(len(vector) == 384 for vector in vectors)


@pytest.mark.model
def test_vectors_are_normalized(model_available):
    vector = embed_query("What is normalization?")
    assert math.sqrt(sum(x * x for x in vector)) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.model
def test_similar_meaning_scores_higher_than_unrelated_text(model_available):
    question = embed_query("How do normal forms reduce redundancy in a database?")
    related = embed_query("Normalization organizes tables to avoid duplicated data.")
    unrelated = embed_query("The football match ended with a late goal.")

    assert cosine_similarity(question, related) > cosine_similarity(question, unrelated)
