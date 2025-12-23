"""
Check LLM Fallback Configuration

This checks if LLM fallback is properly configured in the SQL agent
"""

import os
from pathlib import Path

print("=" * 60)
print("LLM FALLBACK DIAGNOSTIC")
print("=" * 60)

# Check if SQL agent file exists
sql_agent_path = Path("src/agents/sql/agent.py")
if not sql_agent_path.exists():
    print("❌ SQL agent file not found!")
    exit(1)

print(f"\n✅ Found: {sql_agent_path}")

# Read the file
with open(sql_agent_path, "r", encoding="utf-8") as f:
    content = f.read()

# Check for LLM fallback indicators
indicators = {
    "LLM fallback call": "llm" in content.lower() and "fallback" in content.lower(),
    "Template match threshold check": "threshold" in content.lower()
    or "confidence" in content.lower(),
    "SQL generation from LLM": "generate" in content.lower()
    and "sql" in content.lower(),
}

print("\n🔍 Checking for LLM fallback components:\n")
for indicator, present in indicators.items():
    status = "✅" if present else "❌"
    print(f"   {status} {indicator}")

# Look for specific patterns
print("\n📝 Looking for specific patterns:\n")

patterns = {
    "LLMFallbackService": "LLMFallbackService",
    "generate_sql": "generate_sql",
    "below threshold": "below threshold" or "< threshold" or "threshold >",
}

for pattern_name, pattern in patterns.items():
    if pattern in content:
        print(f"   ✅ Found: {pattern_name}")
        # Find the line
        for i, line in enumerate(content.split("\n"), 1):
            if pattern in line:
                print(f"      Line {i}: {line.strip()[:80]}")
                break
    else:
        print(f"   ❌ NOT found: {pattern_name}")

print("\n" + "=" * 60)
print("ANALYSIS:")
print("=" * 60)

if "LLMFallbackService" not in content:
    print("❌ LLM fallback service not imported or used!")
    print("\nThe SQL agent should:")
    print("1. Check if template confidence < threshold")
    print("2. If yes, call LLMFallbackService.generate_sql()")
    print("3. Execute the generated SQL")
else:
    print("✅ LLM fallback service is present")
    print("\nCheck if it's being called when template match fails")

# Check for the actual fallback logic
if "if" in content and "threshold" in content.lower():
    print("\n✅ Threshold checking logic exists")
else:
    print("\n❌ No threshold checking logic found!")
    print("   Add: if best_match['confidence'] < 0.75: use_llm_fallback()")
