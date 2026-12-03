import json

class Evaluation:
    def __init__(self):
        self.file_name = "test_prompts.json"

    def read_json(self):
        print("in function")
        with open(self.file_name, "r", encoding="utf-8") as f: 
            self.data = json.load(f)
            print("list length:", len(self.data))
        
        #for i in range(len(self.data)):
        #    print(self.data[i])
       
       
        return self.data
        #print(self.data)

    def write_json(self, data):
        with open("processed." + self.file_name, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        print("Daten erfolgreich gespeichert!")
