# src/hotel_booking_bot/ui.py
# author: paul hinrichs

import gradio as gr
from hotel_booking_bot.dialogue import ConversationManager

THEME = gr.themes.Base().set(
    button_primary_background_fill="#1F2A44",
    button_primary_background_fill_hover="#74D1E7",
    button_primary_text_color="#FFFFFF",
    button_primary_text_color_hover="#FFFFFF",
)

CSS = """
#chat [data-testid="user"] { backround: #74D1E7 !important; color: #1F2A44 !important; }
#chat [data-testid="bot"] { backround: #1F2A44 !important; color: #FFFFFF !important; }
"""

def _msg(role: str, content: str) -> dict[str, str]:
    return {"role": role, "content": content}

def launch_ui(manager: ConversationManager) -> None:
    build_demo(manager).launch(theme=THEME, css=CSS)

def build_demo(manager: ConversationManager) -> gr.Blocks:
    def init():
        turn = manager.start()
        return (
            [_msg("assistant", turn.response)],
            turn.session,
            gr.update(value="", interactive=True),
        )

    def respond(text, history, session):
        text = (text or "").strip()
        if not text or not session.active:
            return history, session, gr.update(value="")

        turn  = manager.handle_response(text, session)
        history = [] if turn.clear_history else history + [_msg("user", text)]
        history = history + [_msg("assistant", turn.response)]
        return history, turn.session, gr.update(
            value="", interactive=turn.session.active
        )

    with gr.Blocks(title="InnSider") as demo:
        chat = gr.Chatbot(elem_id="chat")
        box = gr.Textbox(placeholder="Last message", show_label=False)
        new_booking = gr.Button("New booking conversation", variant="primary")
        state = gr.State()

        demo.load(init, outputs=[chat, state, box])
        new_booking.click(init, outputs=[chat, state, box])
        box.submit(respond, [box, chat, state], [chat, state, box])

    return demo