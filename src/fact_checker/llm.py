import json
from typing import Dict, List, Optional
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
# CHANGED: Import directly from pydantic
from pydantic import BaseModel, Field 
from langchain_google_genai import GoogleGenerativeAI
from .config import LLMConfig

# 1. Define the Pydantic Output Schema
class VerdictOutput(BaseModel):
    verdict: str = Field(description="The verdict of the claim: True, False, or Unverifiable")
    reasoning: str = Field(description="Brief reasoning for the verdict")
    evidence: List[str] = Field(description="List of evidence statements used to support the verdict")

class GeminiComparator:
    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or LLMConfig()
        if not self.config.api_key:
            raise ValueError("GEMINI_API_KEY is required. Set it in your environment.")

        # Initialize Model
        self.model = GoogleGenerativeAI(
            google_api_key=self.config.api_key,
            model=self.config.model_name,
            temperature=self.config.temperature
        )

        # 2. Initialize Parser with Pydantic Object
        self.output_parser = JsonOutputParser(pydantic_object=VerdictOutput)

        # 3. Setup Prompt with Format Instructions
        self.prompt_template = PromptTemplate(
            input_variables=["claim", "evidence_block"],
            partial_variables={"format_instructions": self.output_parser.get_format_instructions()},
            template=(
                "You are a World class fact-checking assistant. Compare the CLAIM with the retrieved FACTS.\n"
                "{format_instructions}\n\n"
                "CLAIM:\n{claim}\n\n"
                "FACTS:\n{evidence_block}\n"
            ),
        )

        # 4. Create the Chain
        self.chain = self.prompt_template | self.model | self.output_parser

    def compare(self, claim: str, evidence: List[Dict]) -> Dict:
        # Be resilient to callers passing (results, score) tuples or other shapes
        if isinstance(evidence, tuple) and len(evidence) >= 1 and isinstance(evidence[0], list):
            evidence_list = evidence[0]
        else:
            evidence_list = evidence

        evidence_block = self._build_evidence_block(evidence_list)

        try:
            parsed_result = self.chain.invoke({
                "claim": claim,
                "evidence_block": evidence_block
            })
            
            return parsed_result

        except Exception as e:
            return {
                "verdict": "Unverifiable",
                "reasoning": f"Error parsing response: {str(e)}",
                "evidence": [],
            }

    @staticmethod
    def _build_evidence_block(evidence: List[Dict]) -> str:
        if not evidence:
            return "No supporting facts were retrieved."
        lines = []
        for idx, item in enumerate(evidence, 1):
            # Defensive: if item is a dict, use .get; otherwise coerce/format.
            if isinstance(item, dict):
                statement = item.get("statement", "")
                source = item.get("source", "")
                date = item.get("date", "")
            else:
                # Fall back to string representation for non-dict items
                statement = str(item)
                source = ""
                date = ""

            lines.append(
                f"{idx}. Statement: {statement}\n"
                f"   Source: {source}\n"
                f"   Date: {date}"
            )
        return "\n".join(lines)