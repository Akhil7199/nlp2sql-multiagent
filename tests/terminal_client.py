import requests
import json
import sys
# Try to import tabulate for pretty tables; fallback to basic formatting if not found
try:
    from tabulate import tabulate
except ImportError:
    tabulate = None

def run_terminal_client():
    """
    Terminal client for RIAA Prime.
    Displays metadata, formatted SQL tables, and live narrative streams.
    """
    url = "http://127.0.0.1:8000/api/query"
    
    print("\n" + "="*60)
    print("🚀 RIAA PRIME TERMINAL CLIENT")
    print("="*60)
    
    while True:
        try:
            query = input("\n💬 Enter your query (or 'exit' to quit): ").strip()
            
            if not query:
                continue
            if query.lower() in ['exit', 'quit', 'q']:
                print("Goodbye!")
                break

            payload = {"query": query}
            print("\n⏳ Processing journey...")
            
            with requests.post(url, json=payload, stream=True) as r:
                if r.status_code != 200:
                    print(f"❌ Error: Server returned status {r.status_code}")
                    continue

                full_narrative = ""
                
                for line in r.iter_lines():
                    if not line:
                        continue
                    
                    decoded_line = line.decode('utf-8')
                    if not decoded_line.startswith("data: "):
                        continue
                    
                    data_str = decoded_line.replace("data: ", "")
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    # 1. Handle Metadata (Includes Table Data)
                    if data.get("type") == "metadata":
                        print("\n📊 [PIPELINE METADATA]")
                        print(f"📍 Journey:  {' -> '.join(data.get('journey', []))}")
                        print(f"⏱️ Latency:  {data.get('latency_ms', 0)/1000:.1f}s")
                        
                        # --- SQL Table Rendering ---
                        sql_info = data.get("payload", {}).get("data", {})
                        rows = sql_info.get("rows", [])
                        cols = sql_info.get("columns", [])

                        if rows and cols:
                            print(f"\n✅ SQL Results: Found {sql_info.get('total_rows', len(rows))} rows.")
                            if tabulate:
                                # Render using tabulate grid
                                print(tabulate(rows, headers=cols, tablefmt="grid"))
                            else:
                                # Fallback basic table rendering
                                header = " | ".join(str(c).upper() for c in cols)
                                print("-" * len(header))
                                print(header)
                                print("-" * len(header))
                                for row in rows[:10]: # Limit preview to first 10
                                    print(" | ".join(str(row.get(c, "")) for c in cols))
                                if len(rows) > 10:
                                    print(f"... and {len(rows) - 10} more rows.")
                        
                        # Show Citations
                        citations = data.get("payload", {}).get("citations", [])
                        if citations:
                            print(f"\n📚 RAG Found: {len(citations)} source citations.")
                        
                        print("\n" + "-" * 30)
                        print("📝 ANALYSIS SUMMARY:")

                    # 2. Handle Narrative Stream
                    elif data.get("type") == "content":
                        chunk = data.get("delta", "")
                        full_narrative += chunk
                        print(chunk, end="", flush=True)

                    elif data.get("type") == "error":
                        print(f"\n❌ SERVER ERROR: {data.get('message')}")
                        if "error_details" in data:
                            print(f"Details: {data['error_details']}")

                print("\n" + "="*60)

        except KeyboardInterrupt:
            print("\nStopped by user.")
            break
        except Exception as e:
            print(f"\n❌ Connection Error: {str(e)}")
            print("Is your main.py server running on http://127.0.0.1:8000?")

if __name__ == "__main__":
    run_terminal_client()