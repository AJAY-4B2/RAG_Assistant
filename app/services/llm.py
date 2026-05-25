"""
LLM integration service.
Supports OpenAI, Gemini, Claude (Anthropic), and Mistral.
"""
import os
import logging
from typing import Tuple

logger = logging.getLogger(__name__)


def call_llm(prompt: str) -> Tuple[str, int]:
    """
    Send a prompt to the configured LLM and return (reply_text, tokens_used).
    Raises descriptive exceptions on failure.
    """
    provider = os.getenv("LLM_PROVIDER", "claude").lower()
    api_key = os.getenv("LLM_API_KEY", "")

    if not api_key:
        raise ValueError("LLM_API_KEY is not set. Please configure your .env file.")

    if provider == "openai":
        return _call_openai(prompt, api_key)
    elif provider == "gemini":
        return _call_gemini(prompt, api_key)
    elif provider == "claude":
        return _call_claude(prompt, api_key)
    elif provider == "mistral":
        return _call_mistral(prompt, api_key)
    else:
        raise ValueError(f"Unknown LLM provider: '{provider}'. Choose from: openai, gemini, claude, mistral")


def _call_claude(prompt: str, api_key: str) -> Tuple[str, int]:
    """Call Anthropic Claude API."""
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=1024,
            temperature=0.2,
            messages=[{"role": "user", "content": prompt}],
        )
        reply = response.content[0].text.strip()
        tokens_used = response.usage.input_tokens + response.usage.output_tokens
        return reply, tokens_used
    except anthropic.AuthenticationError:
        raise ValueError("Invalid Claude API key. Check your LLM_API_KEY in .env.")
    except anthropic.RateLimitError:
        raise RuntimeError("Claude API rate limit exceeded. Please wait and try again.")
    except anthropic.APITimeoutError:
        raise TimeoutError("Claude API request timed out. Please try again.")
    except Exception as e:
        logger.error(f"Claude API error: {e}")
        raise RuntimeError(f"Claude API error: {str(e)}")


def _call_openai(prompt: str, api_key: str) -> Tuple[str, int]:
    """Call OpenAI API."""
    try:
        import openai
        client = openai.OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            temperature=0.2,
            messages=[{"role": "user", "content": prompt}],
        )
        reply = response.choices[0].message.content.strip()
        tokens_used = response.usage.total_tokens
        return reply, tokens_used
    except openai.AuthenticationError:
        raise ValueError("Invalid OpenAI API key. Check your LLM_API_KEY in .env.")
    except openai.RateLimitError:
        raise RuntimeError("OpenAI API rate limit exceeded. Please wait and try again.")
    except openai.APITimeoutError:
        raise TimeoutError("OpenAI API request timed out. Please try again.")
    except Exception as e:
        logger.error(f"OpenAI API error: {e}")
        raise RuntimeError(f"OpenAI API error: {str(e)}")


def _call_gemini(prompt: str, api_key: str) -> Tuple[str, int]:
    """Call Google Gemini API."""
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-pro")
        generation_config = genai.types.GenerationConfig(temperature=0.2)
        response = model.generate_content(prompt, generation_config=generation_config)
        reply = response.text.strip()
        # Gemini doesn't always expose token count; estimate
        tokens_used = len(prompt.split()) + len(reply.split())
        return reply, tokens_used
    except Exception as e:
        err = str(e).lower()
        if "api key" in err or "invalid" in err:
            raise ValueError("Invalid Gemini API key. Check your LLM_API_KEY in .env.")
        elif "quota" in err or "rate" in err:
            raise RuntimeError("Gemini API rate limit exceeded. Please wait and try again.")
        logger.error(f"Gemini API error: {e}")
        raise RuntimeError(f"Gemini API error: {str(e)}")


def _call_mistral(prompt: str, api_key: str) -> Tuple[str, int]:
    """Call Mistral AI API."""
    try:
        from mistralai.client import MistralClient
        from mistralai.models.chat_completion import ChatMessage
        client = MistralClient(api_key=api_key)
        messages = [ChatMessage(role="user", content=prompt)]
        response = client.chat(
            model="mistral-small",
            messages=messages,
            temperature=0.2,
        )
        reply = response.choices[0].message.content.strip()
        tokens_used = response.usage.total_tokens
        return reply, tokens_used
    except Exception as e:
        err = str(e).lower()
        if "unauthorized" in err or "api key" in err:
            raise ValueError("Invalid Mistral API key. Check your LLM_API_KEY in .env.")
        elif "rate" in err or "limit" in err:
            raise RuntimeError("Mistral API rate limit exceeded. Please wait and try again.")
        logger.error(f"Mistral API error: {e}")
        raise RuntimeError(f"Mistral API error: {str(e)}")
