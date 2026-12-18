# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from unittest.mock import Mock, patch, AsyncMock
from llama_index.core.schema import TextNode
from graphrag_toolkit.lexical_graph.indexing.extract.llm_proposition_extractor import LLMPropositionExtractor


class TestLLMPropositionExtractorInitialization:
    """Tests for LLMPropositionExtractor initialization."""
    
    def test_class_name(self):
        """Verify class_name returns correct name."""
        assert LLMPropositionExtractor.class_name() == "LLMPropositionExtractor"
    
class TestLLMPropositionExtractorMocked:
    """Tests for LLMPropositionExtractor with mocked LLM."""
    
    @pytest.mark.asyncio
    @patch('graphrag_toolkit.lexical_graph.indexing.extract.llm_proposition_extractor.GraphRAGConfig')
    async def test_aextract_with_mock_llm(self, mock_config_class):
        """Verify aextract works with mocked LLM."""
        from llama_index.core.llms import MockLLM
        
        # Configure the mock class attributes
        mock_config_class.extraction_llm = MockLLM()
        mock_config_class.enable_cache = False
        mock_config_class.extraction_num_threads_per_worker = 1
        
        extractor = LLMPropositionExtractor()
        
        # Mock the extraction to return empty results - use AsyncMock for async methods
        extractor._extract_propositions_for_nodes = AsyncMock(return_value=[])
        
        nodes = [TextNode(text="test", id_="node1")]
        result = await extractor.aextract(nodes)
        
        assert isinstance(result, list)
    
    @pytest.mark.asyncio
    @patch('graphrag_toolkit.lexical_graph.indexing.extract.llm_proposition_extractor.GraphRAGConfig')
    async def test_aextract_empty_nodes(self, mock_config_class):
        """Verify aextract handles empty node list."""
        from llama_index.core.llms import MockLLM
        
        # Configure the mock class attributes
        mock_config_class.extraction_llm = MockLLM()
        mock_config_class.enable_cache = False
        mock_config_class.extraction_num_threads_per_worker = 1
        
        extractor = LLMPropositionExtractor()
        extractor._extract_propositions_for_nodes = AsyncMock(return_value=[])
        
        result = await extractor.aextract([])
        
        assert isinstance(result, list)
        assert len(result) == 0


class TestLLMPropositionExtractorCustomPrompt:
    """A custom template written before the system/user split still gets the chunk."""

    @pytest.mark.asyncio
    @pytest.mark.filterwarnings('ignore::UserWarning')
    async def test_a_template_naming_text_is_sent_as_one_message_with_the_chunk(self):
        from llama_index.core.llms import MockLLM
        from llama_index.core.prompts import PromptTemplate
        from graphrag_toolkit.lexical_graph.utils import LLMCache

        extractor = LLMPropositionExtractor(llm=LLMCache(llm=MockLLM(), enable_cache=False), prompt_template='Extract propositions.\n<text>\n{text}\n</text>')

        with patch.object(LLMCache, 'predict', return_value='') as predict:
            await extractor._extract_propositions('Acme signed.', 'contract.txt')

        (prompt,), args = predict.call_args
        assert isinstance(prompt, PromptTemplate)
        assert prompt.format(**args) == 'Extract propositions.\n<text>\n{text}\n</text>'.replace('{text}', 'Acme signed.')
