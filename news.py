import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.metrics import mean_squared_error
import json
import time
import re
import warnings
warnings.filterwarnings('ignore')

class ArduinoHAL:
    def __init__(self):
        self.simulate_mode = True
        
    def sd_card_init(self, cs_pin=4):
        print("[SD Card] Initialized on CS pin", cs_pin)
        return True
    
    def sd_card_write_file(self, filename, data):
        with open(filename, 'w') as f:
            f.write(data)
        return True
    
    def lcd_init(self, i2c_addr=0x27, cols=16, rows=2):
        print(f"[LCD] Initialized {cols}x{rows} display at address {hex(i2c_addr)}")
        return True
    
    def lcd_print(self, text, line=0, col=0):
        print(f"[LCD Line {line}] {text}")
    
    def lcd_clear(self):
        print("[LCD] Cleared")
    
    def wifi_init(self, ssid, password):
        print(f"[WiFi] Connected to {ssid}")
        return True
    
    def fetch_news_rss(self, feed_url):
        return [
    "Artificial intelligence and machine learning in healthcare",
    "Deep learning improves image recognition systems",
    
    "Climate change and global warming affect environment",
    "Agriculture suffers due to climate conditions",
    
    "Football world cup and sports tournaments",
    "Cricket matches attract millions of fans",
    
    "Stock market and banking sector growth",
    "Economic trends influence financial markets",
    
    "Cybersecurity threats and data protection",
    "Blockchain and cryptocurrency technology"
]

class TopicExtractor:
    def __init__(self, n_topics=5):
        self.n_topics = n_topics
        self.vectorizer = None
        self.nmf_model = None
        self.feature_names = None
    
    def preprocess_documents(self, docs):
        processed = []
        for doc in docs:
            doc = doc.lower()
            doc = re.sub(r'[^a-z\s]', '', doc)
            processed.append(doc)
        return processed
    
    def vectorize_documents(self, docs):
        self.vectorizer = TfidfVectorizer(stop_words='english')
        X = self.vectorizer.fit_transform(docs)
        self.feature_names = self.vectorizer.get_feature_names_out()
        return X
    
    def extract_topics(self, X):
        self.nmf_model = NMF(
            n_components=self.n_topics,
            random_state=42,
            alpha_W=0.1,
            alpha_H=0.1,
            l1_ratio=0.5
        )
        W = self.nmf_model.fit_transform(X)
        H = self.nmf_model.components_
        return W, H
    
    def get_topics(self):
        topics = []
        used_words = set()

        for topic_idx, topic in enumerate(self.nmf_model.components_):
            top_indices = topic.argsort()[::-1]
            
            words = []
            for i in top_indices:
                word = self.feature_names[i]
                if word not in used_words:
                    words.append(word)
                    used_words.add(word)
                if len(words) == 5:
                    break

            topics.append(words)

        return topics
class NewsAnalyzer:
    def __init__(self, hardware):
        self.hardware = hardware
        self.extractor = TopicExtractor()
        self.documents = []
    
    def fetch_news(self):
        self.hardware.lcd_print("Fetching news...")
        self.documents = self.hardware.fetch_news_rss("dummy")
        print("Fetched", len(self.documents), "articles")
    
    def process(self):
        docs = self.extractor.preprocess_documents(self.documents)
        X = self.extractor.vectorize_documents(docs)
        W, H = self.extractor.extract_topics(X)
        
        error = np.sqrt(mean_squared_error(X.toarray(), np.dot(W, H)))
        
        topics = self.extractor.get_topics()
        
        print("\nTopics:")
        for i, t in enumerate(topics):
            print(f"Topic {i+1}:", ", ".join(t))
        
        print("\nReconstruction Error:", error)
        
        return topics, error
    
    def generate_report(self, topics, error):
        report = "NEWS TOPIC EXTRACTION REPORT\n\n"
        report += f"Reconstruction Error: {error}\n\n"
        for i, t in enumerate(topics):
            report += f"Topic {i+1}: {', '.join(t)}\n"
        print("\n" + report)
        self.hardware.sd_card_write_file("report.txt", report)

def main():
    hardware = ArduinoHAL()
    hardware.sd_card_init()
    hardware.lcd_init()
    hardware.wifi_init("SSID", "PASSWORD")
    
    analyzer = NewsAnalyzer(hardware)
    
    while True:
        print("\n1. Fetch News")
        print("2. Extract Topics")
        print("3. Generate Report")
        print("4. Exit")
        
        ch = input("Enter choice: ")
        
        if ch == '1':
            analyzer.fetch_news()
        elif ch == '2':
            topics, error = analyzer.process()
        elif ch == '3':
            analyzer.generate_report(topics, error)
        elif ch == '4':
            break

if __name__ == "__main__":
    main()