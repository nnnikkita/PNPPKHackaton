import streamlit as st
import requests, pandas as pd
from PIL import Image
from io import BytesIO

API = "http://localhost:8000"
st.set_page_config(page_title="PU-13 Vision", page_icon="🧭", layout="wide")
st.title("PU-13 Vision")
st.caption("Автоматизированный визуальный контроль испытаний навигационной системы")

try:
    health = requests.get(f"{API}/health", timeout=2).json()
except Exception:
    st.error("Backend недоступен. Запустите API: uvicorn app.main:app --reload")
    st.stop()

if not health.get("ocr"):
    st.warning(
        "Tesseract не найден. Поля получат статус ocr_unavailable, "
        "пока не установлен Tesseract с языками eng и rus."
    )

try:
    config_items = requests.get(f"{API}/api/configs", timeout=10).json()
except Exception as exc:
    st.error(f"Не удалось получить список конфигураций: {exc}")
    config_items = []
config_labels = {
    item["name"]: f'{item.get("title") or item["name"]} ({item["name"]})'
    for item in config_items
}

tab1, tab2, tab3 = st.tabs(["Инженер-испытатель", "Архив циклов", "Руководитель / аналитика"])
with tab1:
    st.subheader("Новый цикл / ретроспективная обработка")
    st.info("MVP анализирует видеозапись и ZIP с изображениями. Физические команды на ПУ-13 пока не отправляются.")
    if config_labels:
        config_name = st.selectbox(
            "Конфигурация ROI",
            options=list(config_labels),
            format_func=config_labels.get,
        )
    else:
        config_name = "pu13_default.json"
        st.error("В backend/configs нет JSON-конфигураций.")
    uploaded = st.file_uploader(
        "PNG/JPG, видео MP4/AVI/MOV или ZIP с изображениями",
        type=["png", "jpg", "jpeg", "bmp", "webp", "mp4", "avi", "mov", "zip"],
    )
    if uploaded and st.button("Обработать запись", type="primary"):
        with st.spinner("Извлечение кадров и распознавание..."):
            try:
                resp=requests.post(f"{API}/api/process",
                    params={"config_name": config_name},
                    files={"file":(uploaded.name,uploaded.getvalue(),uploaded.type or "application/octet-stream")},
                    timeout=600)
                if resp.ok:
                    st.session_state["cycle"] = resp.json()
                else: st.error(resp.text)
            except Exception as e: st.error(str(e))
    cycle=st.session_state.get("cycle")
    if cycle:
        a,b,c=st.columns(3)
        a.metric("Обработано кадров",cycle["frames_processed"])
        b.metric("Доля уверенных полей",f'{cycle["recognition_ratio"]*100:.1f}%')
        c.metric("Статус цикла",cycle["status"])
        for warning in cycle.get("warnings") or []:
            st.warning(warning)
        st.subheader("Лента событий")
        if cycle["events"]:
            st.dataframe(pd.DataFrame(cycle["events"]),use_container_width=True)
        else: st.write("События перехода режима не обнаружены.")
        st.subheader("Распознанные поля")
        rows=[]
        for frame in cycle["results"]:
            for key, f in frame["fields"].items():
                rows.append({"Время":frame["timestamp"],"Поле":f["label"],"Значение":f["value"],
                             "Уверенность":f["confidence"],"Статус":f["status"],
                             "Режим":frame["state"],"Кадр":frame["evidence"]})
        st.dataframe(pd.DataFrame(rows),use_container_width=True)
        selected=st.selectbox("Кадр-доказательство",[r["evidence"] for r in cycle["results"]])
        try:
            img=requests.get(f"{API}/api/evidence/{selected}",timeout=10)
            st.image(Image.open(BytesIO(img.content)),caption=selected,width=800)
        except Exception: st.warning("Не удалось загрузить кадр.")
        csv_resp=requests.get(f'{API}/api/cycles/{cycle["id"]}/csv')
        st.download_button("Скачать CSV-протокол",csv_resp.content,
                           file_name=f'pu13_{cycle["id"]}.csv',mime="text/csv")
with tab2:
    st.subheader("Архив испытаний")
    try:
        cycles=requests.get(f"{API}/api/cycles",timeout=10).json()
        if cycles: st.dataframe(pd.DataFrame(cycles),use_container_width=True)
        else: st.write("Архив пока пуст.")
    except Exception as e: st.error(str(e))
with tab3:
    st.subheader("Сводная аналитика")
    try:
        cycles=requests.get(f"{API}/api/cycles",timeout=10).json()
        if cycles:
            df=pd.DataFrame(cycles)
            x,y,z=st.columns(3)
            x.metric("Всего циклов",len(df))
            y.metric("Средняя доля уверенных полей",f'{df.recognition_ratio.mean()*100:.1f}%')
            z.metric("Циклы с ошибкой/таймаутом",int((df.status!="passed").sum()))
            st.bar_chart(df.set_index("id")["recognition_ratio"])
        else: st.write("Для аналитики обработайте хотя бы одну запись.")
    except Exception as e: st.error(str(e))
