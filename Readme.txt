
Run API server (FastAPI):
1. Create venv (optional)
   python -m venv .venv
   .venv\Scripts\activate

2. Install dependencies
   pip install -r multi-agent-browser-summarizer/requirements.txt

3. Start server
   uvicorn multi-agent-browser-summarizer.server:app --reload --host 127.0.0.1 --port 8000

Open frontend:
4. Open file in browser
   multi-agent-browser-summarizer\frontend\index.html

Usage on the page:
- 输入一个或多个URL（空格分隔），点击“检索”。
- 结果区会显示总结文本与数据源列表。


