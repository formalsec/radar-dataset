"""`compile` imported under other names, in files that import LangGraph:
none of these are agents."""
from re import compile as re_compile
from re import compile

from langgraph.graph import StateGraph

word = re_compile(r"\w+")
digit = compile(r"\d+")
_re_compile = __import__("re").compile
host = _re_compile(r"^[a-z]+$")
