"""No LangGraph import: `x.compile()` on an unknown variable is not an agent."""
import dspy

optimizer = dspy.MIPROv2()
program = optimizer.compile(dspy.Predict("q -> a"), trainset=[])
