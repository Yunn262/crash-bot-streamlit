import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib
import base64
import time

st.set_page_config(page_title="Crash IA + Sniper Neon", layout="wide")
st.title("⚡ Crash IA + Sniper Neon (Manual / Últimos 10)")

# ===== Estilo Neon =====
st.markdown("""
<style>
body {background-color: #000000;}
h1, h2, h3, h4, p, label {color: white !important;}
.block-container {padding-top: 20px;}
.neon {color: #00FFAA; text-shadow: 0 0 5px #00FFAA, 0 0 10px #00FFAA;}
.warning {color: #FF0055; text-shadow: 0 0 5px #FF0055, 0 0 10px #FF0055;}
</style>
""", unsafe_allow_html=True)

# ===== FUNÇÕES DE ALERTA =====
def play_sound(file):
    with open(file, "rb") as audio:
        b64 = base64.b64encode(audio.read()).decode()
        st.markdown(f"""
            <audio autoplay>
            <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
            </audio>
        """, unsafe_allow_html=True)

def neon_alert(title, value, high=True):
    color = "#00FFAA" if high else "#FF0055"
    st.markdown(f"""
    <div style="
        background-color: rgba(10,10,10,0.85);
        padding: 18px;
        border-radius: 12px;
        border: 2px solid {color};
        box-shadow: 0 0 20px {color};
        text-align: center;
        font-size: 22px;
        color: white;">
        <b>{title}</b><br>
        <span style="font-size:34px;">{value}</span>
    </div>
    """, unsafe_allow_html=True)

# ===== INPUT DO HISTÓRICO =====
st.subheader("📥 Inserir Histórico")
manual_input = st.text_area(
    "Cole os últimos crashes (ex: 1.02,1.50,2.34,1.80…)", 
    height=120
)

history = None
if manual_input:
    try:
        history = [float(x) for x in manual_input.replace("\n",",").split(",") if x.strip()]
    except:
        st.error("Formato inválido. Separe os números por vírgula.")

if not history:
    st.info("Cole os últimos crashes acima para começar.")
    st.stop()

# ===== CONVERTER EM DATAFRAME =====
df = pd.DataFrame({"crash": history})
st.write("Histórico carregado:")
st.dataframe(df.tail(10))

# ===== CRIAR FEATURES =====
df["prev1"] = df["crash"].shift(1)
df["prev2"] = df["crash"].shift(2)
df["prev3"] = df["crash"].shift(3)
df = df.dropna()

X = df[["prev1","prev2","prev3"]]
y = df["crash"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ===== TREINAR MLP REGRESSOR =====
st.subheader("🤖 Treinar IA")

if st.button("Treinar Modelo"):
    model = MLPRegressor(hidden_layer_sizes=(64,32), max_iter=500, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)

    st.success(f"Treinamento concluído! MAE = {mae:.3f}")

    st.session_state["model"] = model
    st.session_state["scaler"] = scaler
    st.session_state["last_values"] = df.tail(3)["crash"].tolist()

# ===== PREVISÃO DA PRÓXIMA RODADA =====
st.subheader("📈 Previsão Próxima Rodada")
if "model" in st.session_state:
    last = st.session_state["last_values"]
    input_array = np.array(last).reshape(1,-1)
    input_scaled = st.session_state["scaler"].transform(input_array)

    next_pred = st.session_state["model"].predict(input_scaled)[0]
    st.metric("Próximo Crash estimado:", f"{next_pred:.2f}x")

    if next_pred >= 2:
        neon_alert("🔥 Alta chance", f"{next_pred:.2f}x", high=True)
        play_sound("alert_high.mp3")
    else:
        neon_alert("⚠ Baixa chance", f"{next_pred:.2f}x", high=False)
        play_sound("alert_low.mp3")

# ===== MODO SNIPER =====
st.subheader("🎯 Sniper Avançado")
def sniper_logic(historico, pred, min_bad=3, min_prob=2.0):
    ultimos = historico[-(min_bad+1):]
    ruins = sum([1 for x in ultimos[:-1] if x < 2.0])
    if ruins >= min_bad and pred >= min_prob:
        return True
    return False

sniper_ready = sniper_logic(history, next_pred)
if sniper_ready:
    neon_alert("🎯 SNIPER PRONTO!", "Entrar agora!", high=True)
    play_sound("alert_high.mp3")
else:
    st.info("Aguardando padrão ideal…")

# ===== SALVAR MODELO =====
st.subheader("💾 Salvar Modelo Treinado")
if "model" in st.session_state:
    if st.button("Salvar Modelo (.joblib)"):
        joblib.dump(st.session_state["model"], "modelo_crash.joblib")
        joblib.dump(st.session_state["scaler"], "scaler.joblib")
        st.success("Modelo salvo com sucesso!")

        with open("modelo_crash.joblib","rb") as f:
            st.download_button("⬇ Baixar modelo_crash.joblib", f, "modelo_crash.joblib")
        with open("scaler.joblib","rb") as f:
            st.download_button("⬇ Baixar scaler.joblib", f, "scaler.joblib")
