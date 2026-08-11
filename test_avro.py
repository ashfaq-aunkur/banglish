import avro

def banglish_to_bangla(text: str) -> str:
    return avro.parse(text)

if __name__ == "__main__":
    print("Banglish → Bangla Converter (Avro)")
    print("Type 'exit' to quit\n")
    
    while True:
        text = input("Banglish: ").strip()
        
        if text.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break
            
        if text:
            result = banglish_to_bangla(text)
            print(f"Bangla  : {result}\n")