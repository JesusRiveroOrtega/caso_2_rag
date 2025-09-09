# Caso 2 - Sistema de RAG para asistencia legal

Se desarrolló una web app con Streamlit que contiene un chatbot que sirve como asistencia legal a personas de diferentes niveles académicos. 

Se utilizan los modelos **o4-mini** y **gpt5-nano** para el chatbot. 

Se realiza RAG vectorizando un conjunto de casos de ejemplo con **FAISS** y **all-MiniLM-L6-v2**. 

Primero se debe realizar el guardado de la base de datos vectorial a partir del archivo de Excel sentencias_pasadas.xlsx:
```
python src setup.py
```
Luego se puede ejecutar la web app:

```
streamlit run src/streamlit_app.py
```