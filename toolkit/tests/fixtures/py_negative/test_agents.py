"""Test files are excluded from the scan entirely."""
from crewai import Agent

fake = Agent(role="x", goal="y", backstory="z")
