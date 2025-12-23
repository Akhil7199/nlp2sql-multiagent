"""
Retriever Agent
===============

Retrieves relevant document chunks from the vector store.
Implements the RetrieverAgentBase using Strategy pattern.
"""

from typing import Dict, Any, Optional
import logging
from src.agents.rag.base import RetrieverAgentBase, RetrieverStrategy
from src.agents.rag.models import RetrievalResult, RetrievedChunk
from src.agents.enums import AgentStatus

logger = logging.getLogger(__name__)


class RetrieverAgent(RetrieverAgentBase):
    """
    Concrete implementation of Retriever Agent.
    
    Uses Strategy pattern to support different retrieval methods:
    - Vector similarity search
    - Hybrid (vector + keyword)
    - Keyword-only search
    """
    
    def __init__(
        self,
        strategy: RetrieverStrategy,
        default_top_k: int = 5
    ):
        """
        Initialize Retriever Agent.
        
        Args:
            strategy: Retrieval strategy implementation
            default_top_k: Default number of chunks to retrieve
        """
        super().__init__(strategy)
        self.default_top_k = default_top_k
        logger.info(
            f"RetrieverAgent initialized with strategy: {strategy.get_strategy_name()}"
        )
    
    def load(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Load and validate retrieval input.
        
        Args:
            input_data: Dictionary containing:
                - query: str (required)
                - top_k: int (optional)
                - filters: Dict (optional)
        
        Returns:
            Validated input dictionary
            
        Raises:
            ValueError: If required fields are missing
        """
        if not isinstance(input_data, dict):
            raise ValueError("Input must be a dictionary")
        
        if "query" not in input_data or not input_data["query"]:
            raise ValueError("Query is required")
        
        validated = {
            "query": str(input_data["query"]).strip(),
            "top_k": input_data.get("top_k", self.default_top_k),
            "filters": input_data.get("filters")
        }
        
        if validated["top_k"] <= 0:
            raise ValueError("top_k must be greater than 0")
        
        logger.debug(f"Loaded retrieval input: query='{validated['query']}', top_k={validated['top_k']}")
        return validated
    
    def process(self, data: Dict[str, Any]) -> RetrievalResult:
        """
        Process retrieval request using the configured strategy.
        
        Args:
            data: Validated input data
            
        Returns:
            RetrievalResult with retrieved chunks
        """
        query = data["query"]
        top_k = data["top_k"]
        filters = data.get("filters")
        
        try:
            logger.info(f"Retrieving chunks for query: '{query[:50]}...'")
            
            # Use strategy to retrieve chunks
            chunks = self.strategy.retrieve(
                query=query,
                top_k=top_k,
                filters=filters
            )
            
            logger.info(f"Retrieved {len(chunks)} chunks")
            
            result = RetrievalResult(
                status=AgentStatus.SUCCESS,
                query=query,
                chunks=chunks,
                total_chunks=len(chunks),
                retrieval_strategy=self.strategy.get_strategy_name(),
                reasoning=f"Retrieved {len(chunks)} chunks using {self.strategy.get_strategy_name()} strategy"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Error during retrieval: {str(e)}", exc_info=True)
            return RetrievalResult(
                status=AgentStatus.FAILURE,
                query=query,
                chunks=[],
                total_chunks=0,
                retrieval_strategy=self.strategy.get_strategy_name(),
                reasoning=f"Retrieval failed: {str(e)}"
            )
    
    def save(self, output: RetrievalResult) -> RetrievalResult:
        """
        Save and format retrieval result.
        
        Args:
            output: RetrievalResult to format
            
        Returns:
            Formatted RetrievalResult
        """
        # Log result summary
        if output.status == AgentStatus.SUCCESS:
            logger.info(
                f"Retrieval completed: {output.total_chunks} chunks retrieved "
                f"using {output.retrieval_strategy}"
            )
        else:
            logger.warning(f"Retrieval failed: {output.reasoning}")
        
        return output
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> RetrievalResult:
        """
        Convenience method for direct retrieval.
        
        Args:
            query: User query
            top_k: Number of chunks to retrieve
            filters: Optional metadata filters
            
        Returns:
            RetrievalResult
        """
        input_data = {
            "query": query,
            "top_k": top_k or self.default_top_k,
            "filters": filters
        }
        return self.execute(input_data)

