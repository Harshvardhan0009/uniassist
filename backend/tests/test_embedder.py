"""
Tests for embedding provider selection in app.ingestion.embedder.
"""

import sys
from unittest.mock import MagicMock, patch

import pytest

from app.config import settings
from app.ingestion import embedder


def test_cohere_embeddings_selected_without_importing_torch():
    """Cohere embedding models use CohereEmbeddings without importing torch or HF."""
    mock_cohere_cls = MagicMock()
    mock_instance = MagicMock()
    mock_cohere_cls.return_value = mock_instance

    with (
        patch.object(settings, "EMBEDDING_MODEL", "embed-english-v3.0"),
        patch.object(settings, "COHERE_API_KEY", "test-cohere-key"),
        patch("langchain_cohere.CohereEmbeddings", mock_cohere_cls),
    ):
        before_torch = "torch" in sys.modules
        fn = embedder._build_embedding_function()

    assert fn is mock_instance
    mock_cohere_cls.assert_called_once_with(
        model="embed-english-v3.0",
        cohere_api_key="test-cohere-key",
        max_retries=5,
    )
    if not before_torch:
        assert "torch" not in sys.modules


def test_cohere_embeddings_requires_api_key():
    """Missing COHERE_API_KEY raises a clear ValueError for Cohere models."""
    with (
        patch.object(settings, "EMBEDDING_MODEL", "embed-english-v3.0"),
        patch.object(settings, "COHERE_API_KEY", ""),
    ):
        with pytest.raises(ValueError, match="COHERE_API_KEY"):
            embedder._build_embedding_function()
