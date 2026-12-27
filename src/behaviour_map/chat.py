# Training and evaluation must format chats alike. Qwen3 otherwise thinks before it answers,
# and models without a thinking mode ignore the setting.
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
