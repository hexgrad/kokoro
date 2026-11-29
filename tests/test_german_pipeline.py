import pytest
from kokoro.pipeline import KPipeline

def test_german_pipeline_initialization():
    # Initialize pipeline for German without loading a model (model=False)
    pipeline = KPipeline(lang_code='de', model=False)
    # Verify that the internal language code has been normalized to 'd'
    assert pipeline.lang_code == 'd'
    # Verify that a G2P object has been created (espeak.G2P) and language is set correctly
    assert hasattr(pipeline, 'g2p')
    # The language name should be present in LANG_CODES
    from kokoro.pipeline import LANG_CODES
    assert LANG_CODES[pipeline.lang_code] == 'German'