@echo off
cd /d "%~dp0"
py -3.11 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_models.py
python build_knowledge_base.py
python evaluate_rag.py
python validate_database.py
python score_rag_reviews.py
python -m pytest -q
python validate_project.py
streamlit run app.py
pause
