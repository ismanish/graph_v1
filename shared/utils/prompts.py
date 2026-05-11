from llama_index.core import PromptTemplate
from shared.utils.constants import TAXONOMY_L0, TAXONOMY_L1, TAXONOMY_L2

# ---------------------------------------------------------------------------
# Shared / structural
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TEMPLATE = (
    "You should generate a JSON output that follows exactly the format as below. \n"
    "You are also given descriptions of each field you are supposed to fill in. \n"
    "Return a JSON object that can be directly parsed by a program. \n"
    "Your JSON object should include the JSON block markers. \n"
    "Make sure that you output the full JSON object. It may involve multiple fields and lists. \n"
    "JSON object template: \n"
    "```json{json_object_template}```"
)
SYSTEM_PROMPT_TEMPLATE = PromptTemplate(SYSTEM_PROMPT_TEMPLATE)

# ---------------------------------------------------------------------------
# Ingestion prompts
# ---------------------------------------------------------------------------

SAMPLE_JSON = [
    {"SECTION 1: PROPERTY DESCRIPTION": ["1.1 Location", "1.2 Building Specs"]},
    {"SECTION 2: FINANCIAL TERMS":       ["2.1 Base Rent", "2.2 NNN Obligations"]},
]

TOC_EXTRACT_TEMPLATE = PromptTemplate(
    "You are provided with several images of a real estate document's table of contents.\n"
    "Your task is to generate a JSON-formatted table of contents.\n"
    "The table of contents should be a list of dictionaries. "
    "Each key is a section name and the value is a list of sub-section names within that section.\n"
    "If there is a higher-level grouping (e.g. Part or Chapter above a section), ignore it and only return the section level.\n"
    "Only return the JSON and nothing else.\n"
    "Sample output:\n"
    "{sample_json}\n"
)

BOOK_IMAGE_TO_TEXT_TEMPLATE = PromptTemplate(
    "You are a helpful assistant. Your task is to provide a detailed "
    "description of the image. If the image contains text, please transcribe it "
    "and describe how the text is laid out in the image. "
    "Please be succinct and describe the image in 1 paragraph."
)

# ---------------------------------------------------------------------------
# KG generation prompts
# ---------------------------------------------------------------------------

NODE_GENERATION_TEMPLATE = PromptTemplate(
    "You are a real estate analyst extracting key concepts, facts, entities, and terms "
    "from a real estate document. \n\n"
    "NODES — extract financially and legally significant entities:\n"
    "  • Parties (landlord, tenant, guarantor, broker)\n"
    "  • Property details (address, building area, zoning, lot size)\n"
    "  • Financial terms (base rent, escalations, security deposits, CAM charges)\n"
    "  • Dates and periods (commencement, expiration, renewal options)\n"
    "  • Obligations and conditions (maintenance, insurance, permitted use)\n"
    "  • Valuations and comparables\n\n"
    "Each node name must be concrete and specific (e.g., 'Base Rent Years 1-5' not 'Rent'). "
    "Provide a brief factual summary with exact figures, dates, and dollar amounts. "
    "Label should be a single word: Party, Property, Valuation, LeaseTerm, Obligation, "
    "Date, Amount, Condition, Zoning, Insurance, or RentEscalation.\n\n"
    "RELATIONSHIPS — connect every pair of nodes that have a meaningful link. "
    "Use the exact same names in relationships as in nodes. "
    "Relationship name must be a specific verb phrase (1-3 words) such as:\n"
    "  PAYS, LEASES_TO, REQUIRES, RESTRICTS, SECURES, COMMENCES_ON, EXPIRES_ON,\n"
    "  ESCALATES_TO, COVERS, PERMITS, OBLIGATES, GUARANTEES, LOCATED_AT, RENEWS_FOR,\n"
    "  INSURES, MAINTAINS, REPLACES, EXCEEDS, EQUALS, AMENDS\n"
    "Do NOT use generic names like 'RELATES_TO' or 'ASSOCIATED_WITH'. "
    "Provide a subject-verb-object summary for each relationship.\n"
    "---------------------\n"
    f"Document Section: {{chapter}}\n"
    "{text}"
    "\n---------------------\n"
)

ONT_NODE_SUMMARIZATION_PROMPT_TEMPLATE = PromptTemplate(
    "You are a real estate analyst summarizing key facts from a section of a real estate document.\n"
    f"These concepts are all extracted from one section of a {TAXONOMY_L2} "
    f"in a real estate {TAXONOMY_L1}.\n"
    "Synthesize these into a coherent paragraph covering the financial, legal, "
    "and operational details relevant to this section.\n"
    f"Document Section: {{center_node}}\n"
    "Concept nodes: {concept_nodes}\n"
)

CH_SUMMARIZATION_PROMPT_TEMPLATE = PromptTemplate(
    f"You are a real estate analyst writing a summary of a {TAXONOMY_L2} "
    f"(document type) within a real estate {TAXONOMY_L1} (deal).\n"
    f"You are given a list of section summaries from this {TAXONOMY_L2}.\n"
    "Synthesize these into a single cohesive paragraph capturing the key "
    "financial, legal, and operational information in this document.\n"
    f"{TAXONOMY_L2}: {{center_node}}\n"
    "Section summaries: {concept_nodes}\n"
)
