"""
Prompt templates for LLM poker players.
"""
from ..engine.state import GameState, PlayerState, ActionType


SYSTEM_PROMPT = """You are playing in a No-Limit Texas Hold'em poker tournament. Your goal is to win by accumulating all the chips.

Respond in the EXACT format specified."""


DECISION_PROMPT_TEMPLATE = """## GAME STATE

**Your Hand:** {hole_cards}
**Community Cards:** {community_cards}
**Pot:** ${pot:,}
**Your Stack:** ${your_stack:,}
**Your Position:** {position}
**Blinds:** ${small_blind}/${big_blind}

## OTHER PLAYERS
{player_info}

## ACTION THIS HAND
{action_history}

---

## YOUR TURN

**Valid Actions:**
{valid_actions}

---

**Respond in EXACTLY this format:**

ACTION: [fold/check/call/raise/all-in]
AMOUNT: [number if raising, omit otherwise]
REASONING: [1-2 sentences explaining your decision]

Example responses:
- "ACTION: fold\\nREASONING: My hand is too weak to continue."
- "ACTION: call\\nREASONING: Good pot odds with my draw."
- "ACTION: raise\\nAMOUNT: 500\\nREASONING: Value betting my strong hand."
- "ACTION: all-in\\nREASONING: Short stack, need to push with any equity."
"""


class PokerPromptBuilder:
    """Builds prompts for LLM poker decisions."""

    def __init__(self):
        self.system_prompt = SYSTEM_PROMPT

    def build_decision_prompt(
        self,
        game_state: GameState,
        player: PlayerState
    ) -> str:
        """Build the decision prompt for a player."""
        # Format hole cards
        if player.hole_cards:
            hole_cards = " ".join(self._format_card(c) for c in player.hole_cards)
        else:
            hole_cards = "[hidden]"

        # Format community cards
        community_cards = game_state.format_community_cards()

        # Format position
        position = player.position.value if player.position else f"Seat {player.seat}"

        # Format player info
        player_info = game_state.format_players_info(player.player_id)

        # Format action history
        action_history = game_state.format_action_history()

        # Format valid actions
        valid_actions = game_state.format_valid_actions(player)

        return DECISION_PROMPT_TEMPLATE.format(
            hole_cards=hole_cards,
            community_cards=community_cards,
            pot=game_state.pot,
            your_stack=player.stack,
            position=position,
            small_blind=game_state.small_blind,
            big_blind=game_state.big_blind,
            player_info=player_info,
            action_history=action_history,
            valid_actions=valid_actions,
        )

    def _format_card(self, card: str) -> str:
        """Format a single card for display."""
        suit_symbols = {'h': '♥', 'd': '♦', 'c': '♣', 's': '♠'}
        if len(card) >= 2:
            rank, suit = card[0], card[1]
            return f"{rank}{suit_symbols.get(suit, suit)}"
        return card

    def get_system_prompt(self) -> str:
        """Get the system prompt for the LLM."""
        return self.system_prompt


# Response parsing utilities
def parse_action_response(response: str) -> tuple[ActionType, int, str]:
    """
    Parse an LLM response into action, amount, and reasoning.

    Returns:
        (action_type, amount, reasoning)

    Raises:
        ValueError if parsing fails.
    """
    response = response.strip()
    lines = response.split('\n')

    action_type = None
    amount = 0
    reasoning = ""

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if line.upper().startswith('ACTION:'):
            action_str = line.split(':', 1)[1].strip().lower()
            # Handle variations
            action_str = action_str.replace('-', '').replace(' ', '')
            if action_str == 'allin':
                action_str = 'all-in'
            elif action_str == 'raise' or action_str.startswith('raiseto'):
                action_str = 'raise'
            elif action_str == 'bet':
                action_str = 'bet'

            try:
                action_type = ActionType.from_string(action_str)
            except ValueError:
                # Try to infer from context
                if 'fold' in action_str:
                    action_type = ActionType.FOLD
                elif 'check' in action_str:
                    action_type = ActionType.CHECK
                elif 'call' in action_str:
                    action_type = ActionType.CALL
                elif 'raise' in action_str or 'bet' in action_str:
                    action_type = ActionType.RAISE
                elif 'all' in action_str:
                    action_type = ActionType.ALL_IN
                else:
                    raise ValueError(f"Unknown action: {action_str}")

        elif line.upper().startswith('AMOUNT:'):
            amount_str = line.split(':', 1)[1].strip()
            # Extract number
            amount_str = amount_str.replace('$', '').replace(',', '').strip()
            try:
                amount = int(float(amount_str))
            except ValueError:
                # Try to find a number in the string
                import re
                numbers = re.findall(r'\d+', amount_str)
                if numbers:
                    amount = int(numbers[0])

        elif line.upper().startswith('REASONING:'):
            reasoning = line.split(':', 1)[1].strip()

    if action_type is None:
        raise ValueError(f"Could not parse action from response: {response[:100]}")

    return action_type, amount, reasoning


def validate_action(
    action_type: ActionType,
    amount: int,
    game_state: GameState,
    player: PlayerState
) -> tuple[ActionType, int]:
    """
    Validate and potentially adjust an action.

    Returns:
        (validated_action_type, validated_amount)
    """
    valid_actions = game_state.get_valid_actions(player)
    valid_types = [a[0] for a in valid_actions]

    # If action type is not valid, try to find a reasonable substitute
    if action_type not in valid_types:
        # Try to find a similar action
        if action_type == ActionType.BET and ActionType.RAISE in valid_types:
            action_type = ActionType.RAISE
        elif action_type == ActionType.RAISE and ActionType.BET in valid_types:
            action_type = ActionType.BET
        elif action_type == ActionType.CHECK and ActionType.CALL in valid_types:
            # Can't check, must call - default to fold unless cheap
            call_info = next((a for a in valid_actions if a[0] == ActionType.CALL), None)
            if call_info and call_info[1] <= game_state.big_blind:
                action_type = ActionType.CALL
                amount = call_info[1]
            else:
                action_type = ActionType.FOLD
                amount = 0
        elif ActionType.CHECK in valid_types:
            action_type = ActionType.CHECK
            amount = 0
        else:
            action_type = ActionType.FOLD
            amount = 0

    # Validate amount for bet/raise
    if action_type in (ActionType.BET, ActionType.RAISE):
        action_info = next((a for a in valid_actions if a[0] == action_type), None)
        if action_info:
            _, min_amt, max_amt = action_info
            if amount < min_amt:
                amount = min_amt
            elif amount > max_amt:
                amount = max_amt

    # Get call amount if calling
    if action_type == ActionType.CALL:
        call_info = next((a for a in valid_actions if a[0] == ActionType.CALL), None)
        if call_info:
            amount = call_info[1]

    # All-in amount
    if action_type == ActionType.ALL_IN:
        amount = player.stack

    return action_type, amount
