import ast
import re
import os
import traceback
from typing import Dict, Any
from dotenv import load_dotenv

# Load .env for HF token (independent of main.py)
load_dotenv()
HF_TOKEN = os.getenv("HF_API_TOKEN", None)

# HF Client with fallback
try:
    from huggingface_hub import InferenceClient
    client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else None
    print("✅ HF Client initialized (or fallback ready).")
except Exception as e:
    print(f"⚠️ HF Import Error (using rules only): {e}")
    client = None

def analyze_dsa(code: str, language: str) -> Dict[str, Any]:
    """
    Full DSA analysis: Patterns + Complexity (AST, instant) + Suggestions (HF with fallback).
    Returns dict matching template (no mismatches).
    """
    code_lower = code.lower().strip()
    if not code_lower:
        return {
            "summary": "No code provided.",
            "patterns": {},
            "complexity": {"time": "O(1)", "space": "O(1)", "explanation": "Empty code."},
            "suggestions": ["Paste code to analyze."]
        }

    try:
        # Step 1: DSA Patterns (Keyword-based, instant)
        patterns = {
            "sorting": any(kw in code_lower for kw in ["sort", "sorted", "quicksort", "mergesort", "bubblesort"]),
            "searching": any(kw in code_lower for kw in ["search", "binary", "linear", "find"]),
            "trees": any(kw in code_lower for kw in ["tree", "node", "root", "traverse"]),
            "graphs": any(kw in code_lower for kw in ["graph", "adj", "bfs", "dfs"]),
            "recursion": ("def" in code_lower and code_lower.count("def") > 1) if language == "python" else ("recursive" in code_lower or "factorial" in code_lower),
            "arrays": any(kw in code_lower for kw in ["list", "array", "[", "arr"])
        }
        if language == "java":
            patterns["classes"] = "class" in code_lower

        # Step 2: Complexity via AST (local, <1s)
        complexity = analyze_complexity(code, language)

        # Step 3: Suggestions (HF or rules)
        suggestions = get_llm_suggestions(code, language, patterns, complexity)

        # Summary (for template)
        detected_patterns = [k.title().replace("_", " ") for k, v in patterns.items() if v]
        summary = f"DSA Analysis ({language}): Patterns: {', '.join(detected_patterns) or 'None'}. Complexity: {complexity['time']}/{complexity['space']}."

        return {
            "summary": summary,
            "patterns": patterns,  # Key: "patterns" (dict of bools)
            "complexity": complexity,  # Keys: time, space, explanation
            "suggestions": suggestions  # List of strings
        }
    except Exception as e:
        print(f"❌ Analysis Error: {str(e)}")
        traceback.print_exc()
        return {
            "summary": f"Analysis failed: {str(e)}",
            "patterns": {},
            "complexity": {"time": "O(1)", "space": "O(1)", "explanation": "Error in parsing."},
            "suggestions": [f"Try again or check code syntax."]
        }

def analyze_complexity(code: str, language: str) -> Dict[str, str]:
    """
    AST-based complexity: Instant local parsing (no network).
    """
    lang = language.lower()
    try:
        if lang == "python":
            return python_ast_complexity(code)
        elif lang == "java":
            return java_ast_complexity(code)
        elif lang == "javascript":
            return js_ast_complexity(code)
        else:
            return {"time": "O(1)", "space": "O(1)", "explanation": f"Unsupported: {lang}"}
    except Exception as e:
        print(f"❌ Complexity Parse Error: {str(e)}")
        return {"time": "O(1)", "space": "O(1)", "explanation": f"Parse error: {str(e)}"}

def python_ast_complexity(code: str) -> Dict[str, str]:
    tree = ast.parse(code)
    loops = 0
    recursion_depth = 0
    class Visitor(ast.NodeVisitor):
        def visit_For(self, node):
            nonlocal loops
            loops += 1
            self.generic_visit(node)
        def visit_While(self, node):
            nonlocal loops
            loops += 1
            self.generic_visit(node)
        def visit_FunctionDef(self, node):
            nonlocal recursion_depth
            if any('recur' in arg.arg.lower() or 'self' in arg.arg for arg in node.args.args if hasattr(arg, 'arg')):
                recursion_depth += 1
            self.generic_visit(node)
    visitor = Visitor()
    visitor.visit(tree)
    
    time = "O(n^2)" if loops > 1 else "O(n)" if loops == 1 else "O(1)"
    space = "O(n)" if recursion_depth > 0 else "O(1)"
    explanation = f"AST: {loops} loops, {recursion_depth} recursive calls (Python)."
    return {"time": time, "space": space, "explanation": explanation}

def java_ast_complexity(code: str) -> Dict[str, str]:
    try:
        import javalang
        tree = javalang.parse.parse(code)
        loops = len(list(tree.filter(javalang.tree.ForStatement))) + len(list(tree.filter(javalang.tree.WhileStatement)))
        recursion = len(re.findall(r'recurs|factorial', code, re.I))
        
        time = "O(n^2)" if loops > 1 else "O(n log n)" if loops == 1 and "binary" in code.lower() else "O(n)" if loops == 1 else "O(1)"
        space = "O(n)" if recursion > 0 else "O(1)"
        explanation = f"AST: {loops} loops, {recursion} recursive (Java via javalang)."
        return {"time": time, "space": space, "explanation": explanation}
    except ImportError:
        print("⚠️ javalang not installed – using regex fallback for Java.")
        return java_regex_complexity(code)
    except Exception as e:
        print(f"❌ Java AST Error: {str(e)}")
        return java_regex_complexity(code)

def java_regex_complexity(code: str) -> Dict[str, str]:
    # Regex fallback (instant, improved for binary search)
    code_lower = code.lower()
    loops = len(re.findall(r'for\s*\$', code)) + len(re.findall(r'while\s*\$', code))
    nested_loops = len(re.findall(r'for\s*\$[^)]*\$\s*\{[^}]*for', code))  # Simple nested detect
    recursion = len(re.findall(r'recurs|factorial', code_lower, re.I))
    binary = "binary" in code_lower or "mid" in code_lower
    
    time = "O(n^2)" if nested_loops > 0 else "O(log n)" if binary and loops == 1 else "O(n)" if loops == 1 else "O(1)"
    space = "O(n)" if recursion > 0 else "O(1)"
    explanation = f"Regex: {loops} loops, {recursion} recursive, binary: {binary} (Java fallback)."
    return {"time": time, "space": space, "explanation": explanation}

def js_ast_complexity(code: str) -> Dict[str, str]:
    # Regex fallback (instant)
    loops = len(re.findall(r'for\s*\$', code)) + len(re.findall(r'while\s*\$', code))
    recursion = len(re.findall(r'function\s+\w+\s*\$', code))  # Simple func count
    time = "O(n^2)" if loops > 1 else "O(n)" if loops == 1 else "O(1)"
    space = "O(n)" if recursion > 2 else "O(1)"
    explanation = f"Regex: {loops} loops, {recursion} functions (JS)."
    return {"time": time, "space": space, "explanation": explanation}

def get_llm_suggestions(code: str, language: str, patterns: Dict, complexity: Dict) -> list:
    """
    HF suggestions without timeout arg; instant rule fallback.
    """
    suggestions = []
    if client:
        try:
            print("🧠 Sending request to HuggingFace...")
            prompt = f"Optimize this {language} DSA code for time/space. Patterns: {patterns}. Complexity: {complexity}. Code: {code[:400]}...\nSuggestions:"
            response = client.text_generation(
                prompt, 
                model="Salesforce/codegen-350M-mono",
                max_new_tokens=80, 
                temperature=0.5, 
                do_sample=True
                # Removed timeout – use default
            )
            print("✅ Got response from HuggingFace.")
            suggestions.append(response.strip()[:500])  # Truncate if too long
        except Exception as e:
            print(f"⚠️ HF Error (using rules): {str(e)}")
            # No traceback here to avoid spam
    else:
        print("⚠️ No HF client – using rule-based suggestions.")

    # Always add rule-based (instant fallback)
    if not suggestions or "error" in str(suggestions[-1]).lower():
        code_lower = code.lower()
        if patterns.get("sorting") and complexity["time"] == "O(n^2)":
            suggestions.append("Use quicksort/mergesort for O(n log n) instead of bubble/insertion.")
        if patterns.get("recursion") and complexity["space"] == "O(n)":
            suggestions.append("Add memoization (e.g., HashMap in Java) to optimize space.")
        loops_count = len(re.findall(r'for|while', code_lower))
        if loops_count > 0:
            suggestions.append(f"Optimize {loops_count} loops with early exit or built-ins (e.g., Arrays.sort() in Java).")
        if patterns.get("searching") and "binary" in code_lower:
            suggestions.append("Binary search is O(log n) – ensure input array is sorted.")
        if not suggestions:
            suggestions.append("Code is efficient! Consider adding graphs/trees for advanced DSA.")
    
    return suggestions if suggestions else ["No suggestions available."]