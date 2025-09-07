"""
Minimal Mantella Debug Script - Mimics actual game flow
"""
import json
import logging
import soundfile as sf
import sounddevice as sd
import base64
import os
from pathlib import Path
from src.setup import MantellaSetup
from src.games.fallout4 import Fallout4
from src.output_manager import ChatManager
from src.llm.llm_client import LLMClient
from src.game_manager import GameStateManager
from src.http.communication_constants import communication_constants as comm_consts
from src.tts.xtts import XTTS
import csv

def play_audio(filename: str):
    """Play audio file synchronously"""
    try:
        data, samplerate = sf.read(filename)
        sd.play(data, samplerate)
        sd.wait()  # Wait until audio finishes
    except Exception as e:
        logging.error(f"Could not play audio: {e}")

def select_npc():
    """Let user select an NPC"""
    npc_file = 'data/Fallout4/fallout4_characters.csv'
    npcs = []
    
    with open(npc_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['name'] and row['base_id']:
                npcs.append(row)
    
    print(f"\nFound {len(npcs)} NPCs. Showing first 10:")
    for i, npc in enumerate(npcs[:10], 1):
        print(f"  {i}. {npc['name']}")
    
    choice = input(f"\nSelect NPC (1-10) or press Enter for first: ").strip()
    idx = int(choice) - 1 if choice else 0
    selected = npcs[idx]
    print(f"\n✓ Selected: {selected['name']}\n")
    return selected

def get_test_events(turn: int, npc_name: str) -> list[str]:
    """Generate test events for different scenarios"""
    scenarios = {
        3: ["Preston Garvey picked up Beer Bottle", "Preston Garvey dropped Beer Bottle", 
            f"{npc_name} equipped Dirty Rags", f"{npc_name} unequipped Dirty Rags"],
        6: ["Preston Garvey picked up Wet"] * 3 + ["Preston Garvey dropped Wet"] * 2,
        9: ["Raider is attacking Player"] * 2 + ["Preston Garvey picked up Legendary Weapon", f"{npc_name} entered combat"],
        12: ["Preston Garvey picked up Stimpak", "Raider is attacking Player", "Raider is attacking Player", 
             "Preston Garvey dropped Beer", "Raider is attacking Player"],
    }
    return scenarios.get(turn, [f"Preston Garvey picked up Stimpak", f"{npc_name} equipped Leather Armor"])

def get_mock_image() -> str | None:
    """Get a mock base64-encoded image from test_images folder
    
    Returns:
        Base64 encoded JPEG image string, or None if no images found
    """
    test_images_dir = Path("test_images")
    if not test_images_dir.exists():
        return None
    
    # Look for any image file (jpg, jpeg, png)
    image_files = list(test_images_dir.glob("*.jpg")) + \
                  list(test_images_dir.glob("*.jpeg")) + \
                  list(test_images_dir.glob("*.png"))
    
    if not image_files:
        logging.debug("No test images found in test_images/ folder")
        return None
    
    # Use the first image found
    image_path = image_files[0]
    logging.log(23, f"Using mock image: {image_path.name}")
    
    try:
        with open(image_path, 'rb') as f:
            image_data = f.read()
            return base64.b64encode(image_data).decode('utf-8')
    except Exception as e:
        logging.error(f"Failed to load mock image: {e}")
        return None

def main():
    print("="*60)
    print("Mantella Debug - Mimics Game Flow")
    print("="*60)
    
    # ========== DEBUG CONFIGURATION ==========
    ENABLE_EVENT_SIMULATION = False  # Enable/disable in-game event simulation
    # =========================================
    
    # Initialize Mantella (exactly like main.py)
    config, language_info = MantellaSetup().initialise(
        config_file='config.ini',
        logging_file='logging.log',
        language_file='data/language_support.csv'
    )
    
    # CRITICAL: Disable interruption for debug mode to prevent STT from listening during NPC speech
    config.allow_interruption = False
    
    game = Fallout4(config)
    tts = XTTS(config, game)
    llm_client = LLMClient(config, secret_key_file='GPT_SECRET_KEY.txt', 
                           image_secret_key_file='GPT_SECRET_KEY.txt',
                           function_secret_key_file='GPT_SECRET_KEY.txt')
    chat_manager = ChatManager(config, tts, llm_client)
    game_manager = GameStateManager(game, chat_manager, config, language_info, llm_client, 'STT_SECRET_KEY.txt', 'GPT_SECRET_KEY.txt')
    
    # Mock image injection for vision testing (if vision is enabled)
    if config.vision_enabled and hasattr(llm_client, '_image_client') and llm_client._image_client:
        image_client = llm_client._image_client
        if hasattr(image_client, '_ImageClient__image_manager') and image_client._ImageClient__image_manager:
            mock_image_data = get_mock_image()
            
            if mock_image_data:
                # Replace get_image with our mock version
                def mock_get_image():
                    return mock_image_data
                image_client._ImageClient__image_manager.get_image = mock_get_image
                logging.log(23, "✓ Mock image injection enabled for vision testing")
            else:
                logging.warning("Vision enabled but no test images found in test_images/ folder. Add a .jpg/.png file to test vision.")
    
    # Select NPC
    selected_npc = select_npc()
    
    # Parse NPC data
    base_id = selected_npc['base_id']
    try:
        base_id = int(base_id, 16)
    except:
        base_id = int(base_id)
    
    gender = 0
    if str(selected_npc.get('gender', '')).lower() in ['female', '1', 'f']:
        gender = 1
    
    race = selected_npc.get('race', 'Human')
    if not race.startswith('<') and not race.endswith('Race>'):
        race = f"<{race}Race>"
    
    # Build start conversation request
    start_request = {
        comm_consts.KEY_REQUESTTYPE: comm_consts.KEY_REQUESTTYPE_STARTCONVERSATION,
        comm_consts.KEY_STARTCONVERSATION_WORLDID: "SanctuaryHillsWorld",
        comm_consts.KEY_INPUTTYPE: comm_consts.KEY_INPUTTYPE_MIC,
        comm_consts.KEY_ACTORS: [
            {
                comm_consts.KEY_ACTOR_BASEID: base_id,
                comm_consts.KEY_ACTOR_REFID: base_id,
                comm_consts.KEY_ACTOR_NAME: selected_npc['name'],
                comm_consts.KEY_ACTOR_GENDER: gender,
                comm_consts.KEY_ACTOR_RACE: race,
                comm_consts.KEY_ACTOR_VOICETYPE: f"<{selected_npc.get('fallout4_voice_folder', 'MaleBoston')}>",
                comm_consts.KEY_ACTOR_ISINCOMBAT: False,
                comm_consts.KEY_ACTOR_ISENEMY: False,
                comm_consts.KEY_ACTOR_RELATIONSHIPRANK: 0,
                comm_consts.KEY_ACTOR_ISPLAYER: False,
                comm_consts.KEY_ACTOR_CUSTOMVALUES: {},
                comm_consts.KEY_ACTOR_EQUIPMENT: {}
            },
            {
                comm_consts.KEY_ACTOR_BASEID: 7,
                comm_consts.KEY_ACTOR_REFID: 7,
                comm_consts.KEY_ACTOR_NAME: "Player",
                comm_consts.KEY_ACTOR_GENDER: 0,
                comm_consts.KEY_ACTOR_RACE: "<HumanRace>",
                comm_consts.KEY_ACTOR_VOICETYPE: "<MaleBoston>",
                comm_consts.KEY_ACTOR_ISINCOMBAT: False,
                comm_consts.KEY_ACTOR_ISENEMY: False,
                comm_consts.KEY_ACTOR_RELATIONSHIPRANK: 0,
                comm_consts.KEY_ACTOR_ISPLAYER: True,
                comm_consts.KEY_ACTOR_CUSTOMVALUES: {},
                comm_consts.KEY_ACTOR_EQUIPMENT: {}
            }
        ],
        comm_consts.KEY_CONTEXT: {
            comm_consts.KEY_CONTEXT_LOCATION: "Sanctuary Hills",
            comm_consts.KEY_CONTEXT_TIME: 12,
            comm_consts.KEY_CONTEXT_INGAMEEVENTS: [],  # Empty - game doesn't send greeting events
            comm_consts.KEY_CONTEXT_WEATHER: "Clear",
            comm_consts.KEY_CONTEXT_CUSTOMVALUES: {}
        }
    }
    
    print("="*60)
    print("Starting Conversation")
    print("="*60)
    print("\n🎤 Microphone enabled - speak when prompted")
    print("Press Ctrl+C to quit")
    print("="*60 + "\n")
    
    # Start conversation
    game_manager.start_conversation(start_request)
    
    # After start, clear events for subsequent requests
    empty_context = {
        comm_consts.KEY_CONTEXT_LOCATION: "Sanctuary Hills",
        comm_consts.KEY_CONTEXT_TIME: 12,
        comm_consts.KEY_CONTEXT_INGAMEEVENTS: [],  # Empty after initial greeting
        comm_consts.KEY_CONTEXT_WEATHER: "Clear",
        comm_consts.KEY_CONTEXT_CUSTOMVALUES: {}
    }
    
    # Counter to inject events occasionally (simulating game events)
    turn_counter = 0
    event_simulation_enabled = ENABLE_EVENT_SIMULATION
    
    # Main game loop - exactly like the actual game
    try:
        while True:
            turn_counter += 1
            
            # Simulate in-game events occasionally (like the game does)
            current_context = empty_context.copy()
            if event_simulation_enabled and turn_counter % 3 == 0:
                test_events = get_test_events(turn_counter, selected_npc['name'])
                current_context[comm_consts.KEY_CONTEXT_INGAMEEVENTS] = test_events
                print(f"\n{'='*60}\n📋 RAW EVENTS (turn {turn_counter}): {len(test_events)} events\n{'='*60}")
            else:
                current_context[comm_consts.KEY_CONTEXT_INGAMEEVENTS] = []
            # Continue conversation request
            continue_request = {
                comm_consts.KEY_REQUESTTYPE: comm_consts.KEY_REQUESTTYPE_CONTINUECONVERSATION,
                comm_consts.KEY_CONTINUECONVERSATION_TOPICINFOFILE: 1,
                comm_consts.KEY_CONTEXT: current_context  # Use context with potential events
            }
            
            response = game_manager.continue_conversation(continue_request)
            reply_type = response.get(comm_consts.KEY_REPLYTYPE)
            
            if reply_type == comm_consts.KEY_REPLYTYPE_NPCTALK:
                # NPC is speaking - print, play audio, and continue loop
                if comm_consts.KEY_REPLYTYPE_NPCTALK in response:
                    npc_talk = response[comm_consts.KEY_REPLYTYPE_NPCTALK]
                    speaker = npc_talk.get(comm_consts.KEY_ACTOR_SPEAKER, 'NPC')
                    line = npc_talk.get(comm_consts.KEY_ACTOR_LINETOSPEAK, '')
                    voice_file = npc_talk.get(comm_consts.KEY_ACTOR_VOICEFILE, '')
                    if line:
                        print(f"\n{speaker}: {line}")
                    if voice_file:
                        # Stop STT before playing audio to prevent it from picking up NPC voice
                        if hasattr(game_manager, '_GameStateManager__stt') and game_manager._GameStateManager__stt:
                            game_manager._GameStateManager__stt.stop_listening()
                        play_audio(voice_file)
                # Loop continues to get next sentence
                
            elif reply_type == comm_consts.KEY_REPLYTYPE_PLAYERTALK:
                # Player's turn - get mic input
                print("\n🎤 Your turn - speak now...")
                player_request = {
                    comm_consts.KEY_REQUESTTYPE: comm_consts.KEY_REQUESTTYPE_PLAYERINPUT,
                    comm_consts.KEY_REQUESTTYPE_PLAYERINPUT: "",
                    comm_consts.KEY_CONTEXT: current_context  # Use context with potential events
                }
                response = game_manager.player_input(player_request)
                
                transcribed_text = ""
                if comm_consts.KEY_TRANSCRIBE in response:
                    transcribed_text = response[comm_consts.KEY_TRANSCRIBE]
                    print(f"You: {transcribed_text}")
                
                # Debug: Check what player_input returned
                player_reply_type = response.get(comm_consts.KEY_REPLYTYPE)
                logging.info(f"DEBUG: player_input returned reply_type: {player_reply_type}")
                
                # Handle different response types
                if player_reply_type == comm_consts.KEY_REQUESTTYPE_TTS:
                    # Events need updating - game would update context and call player_input again WITH THE SAME TEXT
                    logging.info("DEBUG: Events updated, re-sending player input...")
                    retry_request = {
                        comm_consts.KEY_REQUESTTYPE: comm_consts.KEY_REQUESTTYPE_PLAYERINPUT,
                        comm_consts.KEY_REQUESTTYPE_PLAYERINPUT: transcribed_text,  # Send the transcribed text again
                        comm_consts.KEY_CONTEXT: current_context
                    }
                    response = game_manager.player_input(retry_request)
                    player_reply_type = response.get(comm_consts.KEY_REPLYTYPE)
                    logging.info(f"DEBUG: Retry returned reply_type: {player_reply_type}")
                
                if player_reply_type == comm_consts.KEY_REPLYTYPE_NPCTALK and comm_consts.KEY_REPLYTYPE_NPCTALK in response:
                    # Player voice is enabled, play it
                    player_voice = response[comm_consts.KEY_REPLYTYPE_NPCTALK]
                    player_voice_file = player_voice.get(comm_consts.KEY_ACTOR_VOICEFILE, '')
                    if player_voice_file:
                        play_audio(player_voice_file)
                
                # Loop continues to get NPC response (LLM is generating in background)
                
            elif reply_type == comm_consts.KEY_REPLYTYPE_ENDCONVERSATION:
                print("\n\nConversation ended.")
                break
                
            else:
                print(f"\nUnknown reply type: {reply_type}")
                break
                
    except KeyboardInterrupt:
        print("\n\nEnding conversation...")
        end_request = {comm_consts.KEY_REQUESTTYPE: comm_consts.KEY_REQUESTTYPE_ENDCONVERSATION}
        game_manager.end_conversation(end_request)
        print("Goodbye!")

if __name__ == "__main__":
    main()

