# --- 1. KÜTÜPHANELERİN İTHAL EDİLMESİ (IMPORT) ---
import streamlit as st
import random
import joblib
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# --- 2. GENİŞLETİLMİŞ VERİ SETİ (INTENTS) ---
# NLTK'daki o samimi diyalogları ML formatına çevirdik
intents = [
    {
        "tag": "selamlama",
        "patterns": ["Selam", "Merhaba", "Hey", "Orada mısın", "Naber"],
        "responses": ["Selam Zeynep! Bugün nasılsın?", "Merhaba! Bugün moralin nasıl bakalım?", "Selam Zeyno, senin için ne yapabilirim?"]
    },
    {
        "tag": "durum_pozitif",
        "patterns": ["İyiyim", "Harikayım", "Süper", "Fena değil", "İyidir"],
        "responses": ["Çok sevindim, hep iyi ol Zeyno! Bugün seni iyi yapan şey nedir?", "Harika! O zaman bugün çok verimli bir kodlama günü olacak."]
    },
    {
        "tag": "durum_negatif",
        "patterns": ["Kötüyüm", "Moralim bozuk", "Yoruldum", "İdare eder", "Çok yoruldum", "Sıkıldım", "Rutin"],
        "responses": ["Ne oldu Zeyno? Bir mola verip Köpük'ü mü sevsen veya gezdirsen mi temiz hava almaya ne dersin?", "Canını sıkma, veri bilimi zor ama sen başarıyorsun!", "Zeynep gibi çok uzun saatler çalışıyorsun, farkındayım. Ama sertifikayı alınca hepsine değecek!", "Moralini yükseltmek için güzel şeylerden konuşalım mı? Belki bir kahve iyi gelir."]
    },
    {
        "tag": "proje_is",
        "patterns": ["Proje", "Ödev", "Çalışmam lazım", "Python", "NLTK", "AI", "Veri bilimi", "Eğitim", "Kod yazalım"],
        "responses": ["Nasıl yardımcı olmamı istersin?, Hadi başlayalım ödevinin konusu nedir?,Ooo tam bir veri bilimci olma yolundasın, çok emek vermek lazım! Başarılar Zeynep.", "Hadi az kaldı, başaracaksın sana inanıyorum! Birlikte bitireceğiz bu işi!", "Bu konular tam bizlik! NLP ve Derin Öğrenme geleceğimiz."]
    },
    {
        "tag": "motivasyon",
        "patterns": ["Başaracağıma inanıyorum", "Çok istiyorum", "İlerlemek istiyorum", "Alanımı seviyorum", "Evet çok seviyorum"],
        "responses": ["Sen çok çalışıyorsun ve asla sıkılmıyorsun. Bu alanda başarılı olacağına güvenim tam Zeyno!", "Harika! Birlikte dirsek çürütüyoruz burada, ben de seninle birlikte öğreniyorum!", "Çetbotları yakında sen yaparsın artık, azmin harika."]
    },
    {
        "tag": "corum",
        "patterns": ["Nerelisin", "Nereden", "Çorum", "Nerede yaşıyorsun"],
        "responses": ["AA Ben de Dünyanın merkezi Çorum'danım!", "Senin yaptığını Çorumlu yapmaz derler, bak biz neler yapıyoruz!", "Dünyanın merkezi Çorum'a selamlar!"]
    },
    {
        "tag": "kariyer",
        "patterns": ["Mesleğin ne", "Ne işle uğraşıyorsun", "Sen nesin", "Kimsin"],
        "responses": ["Ben bir AI asistanıyım ama senin gibi bir veri bilimci adayıyla çalışıyorum!", "Mesleğim senin sorularına cevap vermek, hobim ise veri analizi!", "Zeynep gibi çok uzun saatler çalışıyorum ben de!"]
    },
    {
        "tag": "tesekkur_saat",
        "patterns": ["Teşekkürler", "Sağ ol", "Sağol", "Saat kaç", "Vakit ne", "İnşallah", "Umarım"],
        "responses": ["Rica ederim Zeynep, her zaman yanındayım!", "Lafı bile olmaz, hadi şimdi koda odaklanalım!", f"Şu an sistem saatine göre vakit: {datetime.now().strftime('%H:%M')}. Hadi biraz daha kod yazalım!", "Sana ve Köpük'e de kocaman sevgiler!"]
    },
    {
        "tag": "veda",
        "patterns": ["Güle güle", "Çıkış", "Baybay", "Quit", "Ok", "Görüşürüz"],
        "responses": ["Görüşürüz Zeynep, Köpük'e selamlar!", "Çorum'a sevgilerle! Yarın daha çok çalışacağız, unutma!", "Hoşça kal Zeynep, projelerinde başarılar! Köpük'ü benim yerime sev!"]
    }
]

# --- 3. MODEL EĞİTİMİ (MODEL TRAINING) ---
vectorizer = TfidfVectorizer()
clf = LogisticRegression(random_state=0, max_iter=10000)

patterns = [p for i in intents for p in i['patterns']]
tags = [i['tag'] for i in intents for p in i['patterns']]

x = vectorizer.fit_transform(patterns)
y = tags
clf.fit(x, y)

# --- 4. TAHMİN FONKSİYONU (INFERENCE) ---
def chatbot_response(text):
    input_vec = vectorizer.transform([text])
    predict_tag = clf.predict(input_vec)[0]
    for i in intents:
        if i['tag'] == predict_tag:
            return random.choice(i['responses'])

# --- 5. STREAMLIT ARAYÜZÜ (UI) ---
def main():
    st.set_page_config(page_title="Zeynep'in AI Asistanı", page_icon="🤖", layout="centered")
    
    # Yan Menü (Sidebar) - Hocan bunu çok sevecek
    st.sidebar.title("🛠️ Model Bilgileri")
    st.sidebar.info("Algoritma: Logistic Regression\nVektörleştirme: TF-IDF\nDil: Python")
    st.sidebar.write(f"**Giriş Saati:** {datetime.now().strftime('%H:%M')}")
    
    # Ana Başlık
    st.title("🤖 Zeynep'in Özel Veri Bilimi Asistanı")
    st.markdown("---")
    st.write("Merhaba Veri Bilimci! Seninle veri bilimi yolculuğunda beraberiz.")

    # Mesaj Geçmişini Tutma (Session State)
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Eski mesajları ekrana bas
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Kullanıcıdan mesaj alma
    user_input = st.chat_input("Mesajını buraya yaz Zeynep...")

    if user_input:
        # Kullanıcı mesajını kaydet ve göster
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
        
        # Botun cevabını üret, kaydet ve göster
        response = chatbot_response(user_input)
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)

if __name__ == "__main__":
    main()