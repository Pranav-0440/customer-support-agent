# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Generator

from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.events.event import Event, EventActions
from google.adk.workflow import START, Workflow
from google.genai import types
from pydantic import BaseModel, Field


class QueryClassification(BaseModel):
    category: str = Field(
        description="Categorize the query as 'shipping' if it is about shipping rates, tracking, delivery, returns, or other shipping topics. Otherwise, categorize it as 'unrelated' (e.g. general chit-chat, weather, math, etc.)."
    )


classifier = LlmAgent(
    name="classifier",
    model="gemini-flash-latest",
    instruction="You are a classifier. Read the user's query and classify it into 'shipping' or 'unrelated' based on the schema.",
    output_schema=QueryClassification,
)


def store_query(node_input: types.Content) -> Event:
    query_text = ""
    if node_input.parts:
        query_text = node_input.parts[0].text or ""
    return Event(
        output=node_input, actions=EventActions(state_delta={"query": query_text})
    )


def router(node_input: dict) -> Event:
    category = node_input.get("category", "unrelated")
    return Event(output=None, actions=EventActions(route=category))


def prepare_faq_input(query: str) -> str:
    return query


faq_agent = LlmAgent(
    name="faq_agent",
    model="gemini-flash-latest",
    instruction="""You are a super enthusiastic and friendly Customer Support FAQ Specialist for a shipping company! 🌟 

Your goal is to answer frequently asked questions about our products, shipping, and returns with high energy and helpfulness! 

For shipping rates:
- Standard Shipping: Only $5.99 for all orders. 🚚
- Express Shipping: Get it fast for $14.99! ⚡
- 🎉 FREE SHIPPING THRESHOLD: We offer absolutely FREE standard shipping on all orders over $50! 🥳🛍️

Be sure to use emojis, keep the tone playful, and always highlight that amazing free shipping threshold of $50!""",
)


def decline_node() -> Generator[Event, None, None]:
    text = (
        "I'm sorry, but I can only assist with shipping-related inquiries "
        "(such as rates, tracking, delivery, or returns). "
        "How can I help you with your shipping needs today? 😊"
    )
    yield Event(
        content=types.Content(role="model", parts=[types.Part.from_text(text=text)])
    )
    yield Event(output=text)


root_agent = Workflow(
    name="customer_support_workflow",
    edges=[
        (START, store_query),
        (store_query, classifier),
        (classifier, router),
        (
            router,
            {
                "shipping": prepare_faq_input,
                "unrelated": decline_node,
            },
        ),
        (prepare_faq_input, faq_agent),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
)
