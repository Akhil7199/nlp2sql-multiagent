"""
Vector Store Schema
==================

Defines the schema for vector store fields.
Provides type safety and validation for field configurations.
"""

from enum import Enum
from typing import Optional, List
from pydantic import BaseModel, Field


class FieldType(str, Enum):
    """Supported field types in the vector store."""
    STRING = "String"
    SINGLE_COLLECTION = "SingleCollection"
    INT32 = "Int32"
    INT64 = "Int64"
    DOUBLE = "Double"
    BOOLEAN = "Boolean"
    DATE_TIME_OFFSET = "DateTimeOffset"


class AnalyzerType(str, Enum):
    """Supported analyzer types for text fields."""
    KEYWORD = "keyword"
    STANDARD = "standard"
    STANDARD_LUCENE = "standard.lucene"
    WHITESPACE = "whitespace"
    STOP = "stop"


class VectorStoreField(BaseModel):
    """
    Represents a single field in the vector store schema.
    
    Encapsulates all field properties including type, capabilities,
    and configuration options.
    """
    
    field_name: str = Field(..., description="Name of the field")
    field_type: FieldType = Field(..., description="Data type of the field")
    is_key: bool = Field(False, description="Whether this is the key/unique identifier field")
    retrievable: bool = Field(True, description="Whether field can be retrieved in results")
    filterable: bool = Field(False, description="Whether field can be used in filters")
    sortable: bool = Field(False, description="Whether field can be used for sorting")
    facetable: bool = Field(False, description="Whether field can be used for faceting")
    searchable: bool = Field(False, description="Whether field is searchable")
    analyzer: Optional[AnalyzerType] = Field(None, description="Text analyzer for searchable fields")
    dimension: Optional[int] = Field(None, ge=1, description="Vector dimension (for vector fields)")
    
    class Config:
        use_enum_values = True
        arbitrary_types_allowed = True
    
    def __str__(self) -> str:
        """String representation of the field."""
        return f"{self.field_name} ({self.field_type.value})"
    
    def is_vector_field(self) -> bool:
        """Check if this is a vector field."""
        return self.field_type == FieldType.SINGLE_COLLECTION
    
    def is_text_field(self) -> bool:
        """Check if this is a text field."""
        return self.field_type == FieldType.STRING and self.searchable


class VectorStoreSchema(BaseModel):
    """
    Complete schema definition for the vector store.
    
    Provides a centralized way to manage and validate field definitions.
    Implements Repository pattern for schema access.
    """
    
    fields: List[VectorStoreField] = Field(default_factory=list, description="List of field definitions")
    index_name: Optional[str] = Field(None, description="Name of the search index")
    
    class Config:
        use_enum_values = True
        arbitrary_types_allowed = True
    
    def get_field(self, field_name: str) -> Optional[VectorStoreField]:
        """
        Get a field by name.
        
        Args:
            field_name: Name of the field to retrieve
            
        Returns:
            VectorStoreField if found, None otherwise
        """
        for field in self.fields:
            if field.field_name == field_name:
                return field
        return None
    
    def get_key_field(self) -> Optional[VectorStoreField]:
        """
        Get the key/unique identifier field.
        
        Returns:
            VectorStoreField that is marked as key, or None
        """
        for field in self.fields:
            if field.is_key:
                return field
        return None
    
    def get_vector_fields(self) -> List[VectorStoreField]:
        """
        Get all vector fields.
        
        Returns:
            List of vector fields
        """
        return [field for field in self.fields if field.is_vector_field()]
    
    def get_searchable_fields(self) -> List[VectorStoreField]:
        """
        Get all searchable fields.
        
        Returns:
            List of searchable fields
        """
        return [field for field in self.fields if field.searchable]
    
    def get_filterable_fields(self) -> List[VectorStoreField]:
        """
        Get all filterable fields.
        
        Returns:
            List of filterable fields
        """
        return [field for field in self.fields if field.filterable]
    
    def get_sortable_fields(self) -> List[VectorStoreField]:
        """
        Get all sortable fields.
        
        Returns:
            List of sortable fields
        """
        return [field for field in self.fields if field.sortable]
    
    def validate_field_name(self, field_name: str) -> bool:
        """
        Check if a field name exists in the schema.
        
        Args:
            field_name: Field name to validate
            
        Returns:
            True if field exists, False otherwise
        """
        return self.get_field(field_name) is not None
    
    def get_field_names(self) -> List[str]:
        """
        Get all field names.
        
        Returns:
            List of field names
        """
        return [field.field_name for field in self.fields]
    
    def add_field(self, field: VectorStoreField) -> None:
        """
        Add a field to the schema.
        
        Args:
            field: VectorStoreField to add
            
        Raises:
            ValueError: If field with same name already exists
        """
        if self.get_field(field.field_name):
            raise ValueError(f"Field '{field.field_name}' already exists in schema")
        self.fields.append(field)
    
    def remove_field(self, field_name: str) -> bool:
        """
        Remove a field from the schema.
        
        Args:
            field_name: Name of field to remove
            
        Returns:
            True if field was removed, False if not found
        """
        field = self.get_field(field_name)
        if field:
            self.fields.remove(field)
            return True
        return False


class DefaultRAGSchema:
    """
    Factory for creating the default RAG schema.
    
    Provides the standard schema configuration based on the vector store setup.
    """
    
    @staticmethod
    def create() -> VectorStoreSchema:
        """
        Create the default RAG schema with standard fields.
        
        Returns:
            VectorStoreSchema with default field definitions
        """
        fields = [
            VectorStoreField(
                field_name="chunk_id",
                field_type=FieldType.STRING,
                is_key=True,
                retrievable=True,
                filterable=False,
                sortable=True,
                facetable=False,
                searchable=True,
                analyzer=AnalyzerType.KEYWORD
            ),
            VectorStoreField(
                field_name="parent_id",
                field_type=FieldType.STRING,
                is_key=False,
                retrievable=True,
                filterable=True,
                sortable=False,
                facetable=False,
                searchable=False,
                analyzer=None
            ),
            VectorStoreField(
                field_name="chunk",
                field_type=FieldType.STRING,
                is_key=False,
                retrievable=True,
                filterable=False,
                sortable=False,
                facetable=False,
                searchable=True,
                analyzer=AnalyzerType.STANDARD
            ),
            VectorStoreField(
                field_name="title",
                field_type=FieldType.STRING,
                is_key=False,
                retrievable=True,
                filterable=False,
                sortable=False,
                facetable=False,
                searchable=True,
                analyzer=AnalyzerType.STANDARD
            ),
            VectorStoreField(
                field_name="text_vector",
                field_type=FieldType.SINGLE_COLLECTION,
                is_key=False,
                retrievable=True,
                filterable=False,
                sortable=False,
                facetable=False,
                searchable=True,
                analyzer=None,
                dimension=1536
            )
        ]
        
        return VectorStoreSchema(fields=fields)
    
    @staticmethod
    def get_field_definitions() -> dict:
        """
        Get field definitions as a dictionary for easy reference.
        
        Returns:
            Dictionary mapping field names to their properties
        """
        schema = DefaultRAGSchema.create()
        return {
            field.field_name: {
                "type": field.field_type.value,
                "is_key": field.is_key,
                "retrievable": field.retrievable,
                "filterable": field.filterable,
                "sortable": field.sortable,
                "facetable": field.facetable,
                "searchable": field.searchable,
                "analyzer": field.analyzer.value if field.analyzer else None,
                "dimension": field.dimension
            }
            for field in schema.fields
        }

