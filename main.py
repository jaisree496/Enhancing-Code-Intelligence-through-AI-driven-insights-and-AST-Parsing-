from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import os
import time
import requests
import traceback  # For detailed error logging
from dotenv import load_dotenv
import io
import sys
from typing import Dict, Any

# Load .env
load_dotenv()
JUDGE0_API_KEY = os.getenv("JUDGE0_API_KEY", None)
print(f"🔑 Judge0 Key: {'Set' if JUDGE0_API_KEY else 'Not set (local fallback)'}")

app = FastAPI(title="DSA Code Analyzer")

# Static files (optional – for CSS/JS if added later)
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# Jinja2 Templates
templates = Jinja2Templates(directory="templates")

# Import analysis (with error handling)
try:
    from analysis import analyze_dsa
    print("✅ Analysis module loaded.")
except ImportError as e:
    print(f"❌ Analysis Import Error: {e}")
    traceback.print_exc()
    # Fallback dummy function (ensures no crashes)
    def analyze_dsa(code, language):
        return {
            "summary": "Analysis unavailable due to import error.",
            "patterns": {},
            "complexity": {"time": "O(1)", "space": "O(1)", "explanation": "Module error."},
            "suggestions": ["Install required packages: pip install javalang huggingface-hub."]
        }

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """
    Homepage: Instant load of empty form.
    """
    try:
        return templates.TemplateResponse("home.html", {"request": request})
    except Exception as e:
        print(f"❌ Home Route Error: {str(e)}")
        traceback.print_exc()
        return HTMLResponse(
            content="<h1>Error loading page. Check if templates/home.html exists.</h1>", 
            status_code=500
        )

@app.post("/analyze", response_class=HTMLResponse)
async def analyze_code(
    request: Request,
    language: str = Form(...),
    code: str = Form(...)
):
    """
    Analyze & Execute: With timeouts and logging (no 504/500).
    """
    try:
        print(f"📝 Analyzing: {language} code (len: {len(code)})")
        output = ""
        error = ""
        analysis = None

        if not code.strip():
            error = "No code provided. Please enter some code."
            analysis = analyze_dsa("", language)
        else:
            # Step 1: Execute (with timeout/fallback)
            exec_result = execute_code(code, language)
            output = exec_result.get("stdout", "") or f"Time: {exec_result.get('time', 'N/A')}, Memory: {exec_result.get('memory', 'N/A')}"
            error = exec_result.get("stderr", "") or exec_result.get("error", "")

            # Step 2: Analysis (instant local AST)
            analysis = analyze_dsa(code, language)
            print("✅ Analysis complete.")

        # Render with exact template vars (no mismatches)
        return templates.TemplateResponse("home.html", {
            "request": request,
            "code": code,
            "language": language,
            "output": output,
            "error": error,
            "analysis": analysis  # Matches: summary, patterns, complexity.time/space/explanation, suggestions
        })

    except Exception as e:
        print(f"❌ Internal Error in /analyze: {str(e)}")
        traceback.print_exc()
        return templates.TemplateResponse("home.html", {
            "request": request,
            "code": code,
            "language": language,
            "error": f"Internal Server Error: {str(e)}. Check terminal logs.",
            "analysis": {
                "summary": "Error occurred during processing.",
                "patterns": {},
                "complexity": {"time": "O(1)", "space": "O(1)", "explanation": str(e)},
                "suggestions": ["Try simpler code or restart the server."]
            }
        })

def execute_code(code: str, language: str) -> Dict[str, str]:
    """
    Execute: Judge0 with 30s timeout or local (no lag).
    """
    lang_lower = language.lower()
    print(f"🚀 Executing {lang_lower}...")
    if JUDGE0_API_KEY:
        result = execute_with_judge0(code, lang_lower)
        if "timeout" in str(result.get("error", "")).lower():
            print("⚠️ Judge0 timeout – falling back to local (Python only).")
            if lang_lower == "python":
                return execute_local_python(code)
            else:
                return {"error": "Judge0 timeout. Local execution only supports Python."}
        return result
    elif lang_lower == "python":
        return execute_local_python(code)
    else:
        return {"error": f"No Judge0 key set in .env; local execution only supports Python. For {language}, add a key from rapidapi.com."}

def execute_with_judge0(code: str, language: str) -> Dict[str, str]:
    """
    Judge0: With 30s timeout per request (no hangs).
    """
    lang_map = {"python": 71, "java": 62, "javascript": 63}
    if language not in lang_map:
        return {"error": f"Unsupported language: {language}. Supported: python, java, javascript."}
    
    try:
        url = "https://judge0-ce.p.rapidapi.com/submissions"
        headers = {
            "X-RapidAPI-Key": JUDGE0_API_KEY,
            "X-RapidAPI-Host": "judge0-ce.p.rapidapi.com",
            "Content-Type": "application/json"
        }
        payload = {"language_id": lang_map[language], "source_code": code, "stdin": ""}
        
        # Submit with timeout
        print("📤 Submitting to Judge0...")
        resp = requests.post(url, json=payload, headers=headers, timeout=30)
        if resp.status_code != 201:
            return {"error": f"Submission failed (Status: {resp.status_code}). Check your Judge0 API key."}
        
        token = resp.json()["token"]
        print(f"⏳ Waiting for Judge0 (token: {token[:8]}...)")
        time.sleep(3)  # Reduced wait (3s max for simple code)
        
        # Fetch with timeout
        result_url = f"https://judge0-ce.p.rapidapi.com/submissions/{token}?base64_encoded=false&fields=*"
        result_resp = requests.get(result_url, headers=headers, timeout=30)
        if result_resp.status_code == 200:
            data = result_resp.json()
            status_id = data.get("status", {}).get("id", 0)
            if status_id == 3:  # Accepted
                print("✅ Judge0 execution successful.")
                return {
                    "stdout": data.get("stdout", ""),
                    "stderr": data.get("stderr", ""),
                    "time": data.get("time", "N/A"),
                    "memory": data.get("memory", "N/A")
                }
            else:
                status_desc = data.get("status", {}).get("description", "Unknown")
                return {"error": f"Execution failed: {status_desc} (Status ID: {status_id})"}
        else:
            return {"error": f"Result fetch failed (Status: {result_resp.status_code})."}
    except requests.exceptions.Timeout:
        print("⚠️ Judge0 request timed out (30s).")
        return {"error": "Judge0 timeout (30s). Try simpler code or check internet/API limits."}
    except requests.exceptions.RequestException as e:
        print(f"⚠️ Judge0 network error: {str(e)}")
        return {"error": f"Network error with Judge0: {str(e)}. Check internet or API key."}
    except Exception as e:
        print(f"❌ Unexpected Judge0 error: {str(e)}")
        traceback.print_exc()
        return {"error": f"Unexpected Judge0 error: {str(e)}"}

def execute_local_python(code: str) -> Dict[str, str]:
    """
    Fallback: Local Python execution (restricted globals for safety, instant).
    """
    print("🔧 Using local Python execution...")
    try:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        captured_out = io.StringIO()
        captured_err = io.StringIO()
        sys.stdout = captured_out
        sys.stderr = captured_err
        
        # Restricted environment (safe: no file I/O, limited builtins)
        restricted_globals = {
            "__builtins__": {
                "print": print,
                "range": range,
                "len": len,
                "str": str,
                "int": int,
                "list": list,
                "dict": dict,
                "input": lambda: ""  # No real input
            }
        }
        exec(code, restricted_globals, {})
        
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        
        stdout = captured_out.getvalue().strip()
        stderr = captured_err.getvalue().strip()
        print("✅ Local execution successful.")
        return {
            "stdout": stdout if stdout else "No output (code ran successfully).",
            "stderr": stderr,
            "time": "Local execution (<1s)",
            "memory": "Local execution"
        }
    except SyntaxError as e:
        print(f"⚠️ Syntax error in local exec: {str(e)}")
        return {"stderr": f"Syntax error: {str(e)}", "stdout": ""}
    except Exception as e:
        print(f"⚠️ Runtime error in local exec: {str(e)}")
        return {"stderr": f"Runtime error: {str(e)}", "stdout": ""}

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting DSA Code Analyzer...")
    uvicorn.run(app, host="0.0.0.0", port=3000, reload=True)