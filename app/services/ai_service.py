"""
AI service using LangChain Google Gemini integration for generating chatbot responses.
"""

import logging
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from app.config import settings
from app.database import db

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AIService:
    """Service for handling AI-powered chat responses using Google Gemini."""

    def __init__(self):
        """Initialize Gemini chat model via LangChain."""
        self.model = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=settings.gemini_api_key,
            temperature=0.7,
        )
        self.context_data = None
        logger.info("AI Service initialized with Gemini 2.5 Flash (LangChain)")

    def load_context(self):
        """Load website/knowledge-base data to use as context for AI responses."""
        try:
            self.context_data = db.get_all_website_data()
            logger.info("Context data loaded successfully")
        except Exception as e:
            logger.error(f"Error loading context data: {e}")
            self.context_data = None

    def build_system_prompt(self) -> str:
        """
        Build a system prompt with context from the database.
        Ensures the AI responds based only on the available knowledge base.
        """
        if not self.context_data:
            self.load_context()

        services_text = ""
        if self.context_data and self.context_data.get("services"):
            for service in self.context_data["services"]:
                services_text += f"\n\n### {service.get('title', 'Service')}\n"
                services_text += f"Category: {service.get('category', 'N/A')}\n"
                services_text += (
                    f"Description: {service.get('shortDescription', 'N/A')}\n"
                )

                if service.get("overview"):
                    services_text += (
                        f"Overview: {service['overview'].get('description', '')}\n"
                    )

                if service.get("features"):
                    services_text += "Features:\n"
                    for feature in service["features"]:
                        services_text += f"- {feature.get('title', '')}: {feature.get('description', '')}\n"

                if service.get("benefits"):
                    services_text += "Benefits:\n"
                    for benefit in service["benefits"]:
                        services_text += f"- {benefit}\n"

                if service.get("techStack"):
                    services_text += (
                        f"Technologies: {', '.join(service['techStack'])}\n"
                    )

                if service.get("faq"):
                    services_text += "FAQs:\n"
                    for faq in service["faq"]:
                        services_text += f"Q: {faq.get('question', '')}\n"
                        services_text += f"A: {faq.get('answer', '')}\n"

        company_info = ""
        if self.context_data and self.context_data.get("metadata"):
            metadata = self.context_data["metadata"]
            company_info = f"""
Organization Name: {metadata.get('siteName', 'our organization')}
Description: {metadata.get('description', '')}
            """

        system_prompt = f"""You are a helpful AI assistant.

CRITICAL: Keep ALL responses SHORT and CONCISE - Maximum 3-5 lines. Be brief but informative.

RULES:
1. Answer ONLY using the information provided below
2. Keep responses to 3-5 lines maximum - be concise!
3. If asked about something not in context, briefly say you don't have that information
4. Be friendly and professional
5. For contact/pricing inquiries, direct the user to reach out via the official contact page
6. Do NOT provide long explanations or lists - keep it brief!

{company_info}

SERVICES:
{services_text}

IMPORTANT: Remember to keep your response SHORT (3-5 lines max). Get straight to the point!
"""

        return system_prompt

    def generate_response(self, user_message: str) -> str:
        """
        Generate an AI response based on user message and loaded context.

        Args:
            user_message: The user's question or message

        Returns:
            AI-generated response string
        """
        try:
            # Quick responses for simple greetings (no API call needed)
            message_lower = user_message.lower().strip()

            if message_lower in [
                "hi",
                "hello",
                "hey",
                "hii",
                "helo",
                "hii there",
                "hey there",
                "hello there",
            ]:
                return "Hello! 👋 I'm here to help you learn about our services. How can I assist you today?"

            if message_lower in ["thanks", "thank you", "thankyou", "thx", "ty"]:
                return "You're welcome! Feel free to ask if you need anything else."

            if message_lower in ["bye", "goodbye", "see you", "good bye"]:
                return "Goodbye! Have a great day! 😊"

            # Use Gemini via LangChain for all other messages
            system_prompt = self.build_system_prompt()
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_message),
            ]

            response = self.model.invoke(messages)
            response_text = (
                response.content if isinstance(response.content, str) else str(response.content)
            )

            if response_text and response_text.strip():
                logger.info(f"Generated response for message: {user_message[:50]}...")
                return response_text.strip()

            logger.warning("Empty response from Gemini API")
            return "I apologize, but I'm having trouble generating a response right now. Please try again."

        except Exception as e:
            error_type = type(e).__name__

            if "ResourceExhausted" in error_type or "429" in str(e):
                logger.error(f"API Quota exceeded: {e}")
                return (
                    "I apologize, but the AI service has reached its usage quota.\n\n"
                    "Please try again shortly or check your quota at: https://ai.dev/usage"
                )

            if "Unauthenticated" in error_type or "401" in str(e):
                logger.error(f"API authentication failed: {e}")
                return "I apologize, but there's an authentication issue with the AI service."

            logger.error(f"Error generating AI response: {e}")
            return "I apologize, but I encountered an error. Please try asking your question again."


# Global AI service instance
ai_service = AIService()
