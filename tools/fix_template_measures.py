import json

# Read the templates file
with open("data/templates.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Templates to fix (the 4 gross-to-net templates)
templates_to_fix = [
    "trino_ad052c32",
    "trino_57cdb33e",
    "trino_a206c80f",
    "trino_14b17217",
]

# Fix each template
for template in data["templates"]:
    if template["query_id"] in templates_to_fix:
        sql = template["sql_template"]

        # Replace underscored measures with spaced measures in CASE statements
        sql = sql.replace("= 'GROSS_REVENUE'", "= 'GROSS REVENUE'")
        sql = sql.replace("= 'BASE_REBATE'", "= 'BASE REBATE'")
        sql = sql.replace("= 'ADMIN_FEE'", "= 'ADMIN FEE'")

        template["sql_template"] = sql
        print(f"✅ Fixed {template['query_id']}")

# Save the fixed templates
with open("data/templates.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print("\n✅ All templates fixed!")
