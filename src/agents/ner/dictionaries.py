import re

"""
NER Dictionaries
================
This file acts as the Knowledge Base. 
Update these lists to add new entities without touching the logic code.
"""

# ==============================================================================
# 1. WHITELISTS (Safe Terms)
#    Matches are Case-Insensitive.
# ==============================================================================

GOV_TERMS = [
    "US Government", "United States Government", "Food and Drug Administration",
    "FDA", "Centers for Medicare & Medicaid Services", "CMS",
    "State of New Jersey", "State of California", "Department of Health and Human Services", "HHS"
]

PRODUCT_TERMS = [
    # Generics
    "sneakers", "insulin", "metformin", "atorvastatin",
    # Specifics
    "Pro-X", "Galaxy S24", "iPhone 15", "ThinkPad", "Moderna COVID-19 Vaccine",
    "Rofloxisolo"
]

ORG_TERMS = [
    "Tech Global Inc", "Tech Global", "Pfizer", "Moderna", "OpenAI", "Microsoft",
    "Zinc Health Services", "Ascent Health Solutions", "OptumRx", "Prime Therapeutics"
]

BRAND_TERMS = [
    "NVIDIA", "Intel", "Nike", "Adidas"
]

HUMAN_TERMS = [
    "Elon Musk", "Sam Altman", "Jensen Huang"
]

METRIC_TERMS = [
    "revenue", "profit", "churn rate", "active units", "warranty period", "sales target",
    "net price", "formulary status", "utilization management", "performance guarantees",
    "rebates", "administrative fees", "price protection", "inflation caps"
]

DATE_TERMS = [
    "Q1", "Q2", "Q3", "Q4", "fiscal year", "YTD"
]

# ==============================================================================
# 2. GRAYLISTS (Ambiguous Terms)
#    Matches must be EXACT (Case-Sensitive) to avoid false positives.
# ==============================================================================

GOV_GRAY_TERMS = ["State", "Court", "Commission"]
PRODUCT_GRAY_TERMS = ["Laptop", "Server", "Monitor"]
ORG_GRAY_TERMS = ["Academy", "Institute", "Foundation"]
BRAND_GRAY_TERMS = ["Target", "Apple", "Gap", "Mars", "Coach"]
HUMAN_GRAY_TERMS = ["Mark", "Jobs", "Cook", "Gates"]
DATE_GRAY_TERMS = ["May", "March", "April"]

# ==============================================================================
# 3. INDICATORS (Suffixes/Cues)
#    If a word contains these, it hints at the entity type.
# ==============================================================================

ORG_INDICATORS = [
    "Inc", "LLC", "Ltd", "Corporation", "Corp", "GmbH", "PLC", "Company", "Co"
]

BRAND_INDICATORS = [
    "TM", "®", "©", "Brand", "XR", "SR"
]

# ==============================================================================
# 4. PATTERNS (Regex)
#    Complex formats like IDs.
# ==============================================================================

NDC_PATTERN = re.compile(r"\b(?:\d{4,5}-\d{3,4}-\d{1,2})\b")
HUMAN_PATTERN = re.compile(r"\b([A-Z][a-z]+\s+[A-Z][a-z]+)\b")
ISO_DATE_PATTERN = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")

# ==============================================================================
# 5. BLACKLIST (Stoplist)
#    Words that should NEVER be extracted as entities, even if capitalized.
#    These are often generic legal/business terms that confuse LLMs.
# ==============================================================================

BLACKLIST_TERMS = [
    "channel","Contract", "Contracts", "Agreement", "Agreements", "Party", "Parties", 
    "Vendor", "Client", "Provider", "Member",
    "Service", "Services", "Solution", "Solutions", 
    "TBD", "N/A", "Unknown", "None",
    "Section", "Exhibit", "Appendix", "Page", "Clause",
    "Total", "Date", "Amount", "Price", "Cost", "Value", "Note", "Description",
    "Product", "Brand", "Organization", "Metric"
]