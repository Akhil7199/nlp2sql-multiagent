import requests
import json

def run_test():
    url = "http://127.0.0.1:8000/api/query"
    payload = {"query": "Show me a gross to net waterfall for Rofloxisolo with PBM Zinc, broken out by PBM, brand, product, channel, and fiscal quarter, including quantity, gross revenue, WAC price, base rebate, admin fee, total discounts, net revenue, net price per unit, and net revenue as a percentage of gross."}
    
    print(f"🚀 Sending request to {url}...")
    
    with requests.post(url, json=payload, stream=True) as r:
        for line in r.iter_lines():
            if line:
                data = json.loads(line.decode('utf-8')[6:])
                
                if data["type"] == "metadata":
                    print(f"\n📊 [METADATA RECEIVED]")
                    sql_info = data.get('data', {})
                    rows = sql_info.get('rows', [])

                    if not rows:
                        print(f"\n⚠️  SQL returned 0 rows. Inspecting query...")
                        # This field comes from the 'sql_results' we added to main.py
                        print(f"💻 Query Used:\n{sql_info.get('sql_query')}") 
                    else:
                        print(f"✅ Found {len(rows)} rows.")
                    
                    # Format the list ['NER', 'RAG'] into 'NER -> RAG'
                    journey_str = " -> ".join(data.get('journey', []))
                    print(f"📍 Journey:   {journey_str}")
                    print(f"⏱️ Latency:   {data.get('latency_sec')}")
                    print(f"📚 Citations: {len(data.get('citations', []))} found")
                    print("-" * 50)
                
                elif data["type"] == "content":
                    print(data["delta"], end="", flush=True)

if __name__ == "__main__":
    run_test()