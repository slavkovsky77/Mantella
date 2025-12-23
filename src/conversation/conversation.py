from enum import Enum
import logging
from threading import Thread, Lock
import time
from typing import Any
from src.llm.ai_client import AIClient
from src.llm.sentence_content import SentenceTypeEnum, SentenceContent
from src.characters_manager import Characters
from src.conversation.conversation_log import conversation_log
from src.conversation.action import Action
from src.llm.sentence_queue import SentenceQueue
from src.llm.sentence import Sentence
from src.remember.remembering import Remembering
from src.output_manager import ChatManager
from src.llm.messages import AssistantMessage, SystemMessage, UserMessage
from src.conversation.context import Context
from src.llm.message_thread import message_thread
from src.conversation.conversation_type import conversation_type, multi_npc, pc_to_npc, radiant
from src.character_manager import Character
from src.http.communication_constants import communication_constants as comm_consts
from src.stt import Transcriber
import src.utils as utils
from src.actions.function_manager import FunctionManager
from src.llm.client_base import ClientBase

class conversation_continue_type(Enum):
    NPC_TALK = 1
    PLAYER_TALK = 2
    END_CONVERSATION = 3

class Conversation:
    TOKEN_LIMIT_PERCENT: float = 0.9
    TOKEN_LIMIT_RELOAD_MESSAGES: float = 0.1
    # Whisper prompt limits (total ~224 tokens max)
    WHISPER_PROMPT_MAX_CHARS: int = 850
    DYNAMIC_VOCAB_MAX_TERMS: int = 40
    """Controls the flow of a conversation."""
    def __init__(self, context_for_conversation: Context, output_manager: ChatManager, rememberer: Remembering, llm_client: AIClient, stt: Transcriber | None, mic_input: bool, mic_ptt: bool) -> None:
        
        self.__context: Context = context_for_conversation
        self.__mic_input: bool = mic_input
        self.__mic_ptt: bool = mic_ptt
        self.__allow_interruption: bool = context_for_conversation.config.allow_interruption # allow mic interruption
        logging.debug(f'Conversation initialized with allow_interruption={self.__allow_interruption}')
        self.__is_player_interrupting = False
        self.__stt: Transcriber | None = stt
        self.__events_refresh_time: float = context_for_conversation.config.events_refresh_time  # Time in seconds before events are considered stale
        self.__transcribed_text: str | None = None
        if not self.__context.npcs_in_conversation.contains_player_character(): # TODO: fix this being set to a radiant conversation because of NPCs in conversation not yet being added
            self.__conversation_type: conversation_type = radiant(context_for_conversation.config)
        else:
            self.__conversation_type: conversation_type = pc_to_npc(context_for_conversation.config)        
        self.__messages: message_thread = message_thread(self.__context.config, None)
        self.__output_manager: ChatManager = output_manager
        self.__rememberer: Remembering = rememberer
        self.__llm_client: AIClient = llm_client
        self.__has_already_ended: bool = False
        self.__allow_mic_input: bool = True # this flag ensures mic input is disabled on conversation end
        self.__sentences: SentenceQueue = SentenceQueue()
        self.__generation_thread: Thread | None = None
        self.__generation_start_lock: Lock = Lock()
        # self.__actions: list[Action] = actions
        self.last_sentence_audio_length = 0
        self.last_sentence_start_time = time.time()
        self.__end_conversation_keywords = utils.parse_keywords(context_for_conversation.config.end_conversation_keyword)
        self.__dynamic_vocab: str = ""  # LLM-generated vocabulary for Whisper

    @property
    def has_already_ended(self) -> bool:
        return self.__has_already_ended
    
    @property
    def context(self) -> Context:
        return self.__context
    
    @property
    def output_manager(self) -> ChatManager:
        return self.__output_manager
    
    @property
    def transcribed_text(self) -> str | None:
        return self.__transcribed_text
    
    @property
    def stt(self) -> Transcriber | None:
        return self.__stt
    
    @utils.time_it
    def add_or_update_character(self, new_character: list[Character]):
        """Adds or updates a character in the conversation.

        Args:
            new_character (Character): the character to add or update
        """
        characters_removed_by_update = self.__context.add_or_update_characters(new_character)
        if len(characters_removed_by_update) > 0:
            all_characters = self.__context.npcs_in_conversation.get_all_characters()
            all_characters.extend(characters_removed_by_update)
            self.__save_conversations_for_characters(all_characters, is_reload=True)
        
        # Set LLM debug log path to the character's conversation folder
        self.__update_llm_debug_path()
    
    def __update_llm_debug_path(self):
        """Update LLM debug log path to current character's conversation folder."""
        npc = self.__context.npcs_in_conversation.last_added_character
        if npc and not npc.is_player_character:
            from src.conversation.conversation_log import conversation_log
            from pathlib import Path
            base_name = utils.remove_trailing_number(npc.name)
            folder_name = f'{base_name} - {npc.ref_id}'
            folder_path = Path(conversation_log.game_path) / self.__context.world_id / folder_name
            folder_path.mkdir(parents=True, exist_ok=True)
            ClientBase.set_llm_debug_path(str(folder_path), npc.name)

    @utils.time_it
    def start_conversation(self) -> tuple[str, Sentence | None]:
        """Starts a new conversation.

        Returns:
            tuple[str, sentence | None]: Returns a tuple consisting of a reply type and an optional sentence
        """
        greeting: UserMessage | None = self.__conversation_type.get_user_message(self.__context, self.__messages)
        if greeting:
            self.__messages.add_message(greeting)
            self.__start_generating_npc_sentences()
            return comm_consts.KEY_REPLYTYPE_NPCTALK, None
        else:
            return comm_consts.KEY_REPLYTYPE_PLAYERTALK, None

    @utils.time_it
    def continue_conversation(self) -> tuple[str, Sentence | None]:
        """Main workhorse of the conversation. Decides what happens next based on the state of the conversation

        Returns:
            tuple[str, sentence | None]: Returns a tuple consisting of a reply type and an optional sentence
        """
        if self.has_already_ended:
            return comm_consts.KEY_REPLYTYPE_ENDCONVERSATION, None        
        if self.__llm_client.is_too_long(self.__messages, self.TOKEN_LIMIT_PERCENT):
            # Check if conversation too long and if yes initiate intermittent reload
            self.__initiate_reload_conversation()

        # interrupt response if player has spoken
        if self.__stt and self.__stt.has_player_spoken:
            self.__stop_generation()
            self.__sentences.clear()
            self.__is_player_interrupting = True
            return comm_consts.KEY_REQUESTTYPE_TTS, None
        
        # restart mic listening as soon as NPC's first sentence is processed
        if self.__mic_input and self.__allow_interruption and not self.__mic_ptt and not self.__stt.is_listening and self.__allow_mic_input and not isinstance(self.__conversation_type, radiant):
            # Wait for current NPC audio to finish playing to avoid mic picking up speaker audio
            time_elapsed = time.time() - self.last_sentence_start_time
            remaining_audio_time = self.last_sentence_audio_length - time_elapsed
            if remaining_audio_time > 0:
                logging.debug(f'[Interruption Mode] Waiting {round(remaining_audio_time, 1)} seconds for NPC audio to finish before starting interruption listening')
                time.sleep(remaining_audio_time)
            
            mic_prompt = self.__get_mic_prompt()
            self.__stt.start_listening(mic_prompt)
        
        #Grab the next sentence from the queue
        next_sentence: Sentence | None = self.retrieve_sentence_from_queue()
        
        if next_sentence and len(next_sentence.text) > 0:
            # Stop mic if it's listening (player's turn ended, NPC is talking now)
            if self.__stt and self.__stt.is_listening and not self.__allow_interruption:
                logging.info(f'[MIC DEBUG] Stopping mic - NPC is speaking now')
                self.__stt.stop_listening()
            if {'identifier': comm_consts.ACTION_REMOVECHARACTER} in next_sentence.actions:
                self.__context.remove_character(next_sentence.speaker)
            #if there is a next sentence and it actually has content, return it as something for an NPC to say
            if self.last_sentence_audio_length > 0:
                logging.debug(f'Waiting {round(self.last_sentence_audio_length, 1)} seconds for last voiceline to play')
            # before immediately sending the next voiceline, give the player the chance to interrupt
            while time.time() - self.last_sentence_start_time < self.last_sentence_audio_length:
                if self.__stt and self.__stt.has_player_spoken:
                    self.__stop_generation()
                    self.__sentences.clear()
                    self.__is_player_interrupting = True
                    return comm_consts.KEY_REQUESTTYPE_TTS, None
                time.sleep(0.01)
            self.last_sentence_audio_length = next_sentence.voice_line_duration + self.__context.config.wait_time_buffer
            self.last_sentence_start_time = time.time()
            logging.info(f'[MIC DEBUG] Sending sentence to play: duration={round(next_sentence.voice_line_duration, 2)}s, buffer={self.__context.config.wait_time_buffer}s, total={round(self.last_sentence_audio_length, 2)}s')
            return comm_consts.KEY_REPLYTYPE_NPCTALK, next_sentence
        else:
            #Ask the conversation type here, if we should end the conversation
            if self.__conversation_type.should_end(self.__context, self.__messages):
                self.initiate_end_sequence()
                return comm_consts.KEY_REPLYTYPE_NPCTALK, None
            else:
                #If not ended, ask the conversation type for an automatic user message. If there is None, signal the game that the player must provide it 
                new_user_message = self.__conversation_type.get_user_message(self.__context, self.__messages)
                if new_user_message:
                    self.__messages.add_message(new_user_message)
                    self.__start_generating_npc_sentences()
                    return comm_consts.KEY_REPLYTYPE_NPCTALK, None
                else:
                    # NPC response complete - update vocab for next player input (non-blocking)
                    # DISABLED: Was causing potential VRAM contention issues
                    # self.update_dynamic_vocab()
                    
                    # Wait for the last NPC sentence to finish playing before allowing player input
                    logging.info(f'[MIC DEBUG] continue_conversation returning PLAYERTALK: allow_interruption={self.__allow_interruption}')
                    if not self.__allow_interruption:
                        time_elapsed = time.time() - self.last_sentence_start_time
                        remaining_audio_time = self.last_sentence_audio_length - time_elapsed
                        logging.info(f'[MIC DEBUG] last_sentence_audio_length={round(self.last_sentence_audio_length, 2)}s, time_elapsed={round(time_elapsed, 2)}s, remaining={round(remaining_audio_time, 2)}s')
                        if remaining_audio_time > 0:
                            logging.info(f'[MIC DEBUG] Waiting {round(remaining_audio_time, 1)} seconds for NPC audio to finish before listening for player input')
                            time.sleep(remaining_audio_time)
                            logging.info(f'[MIC DEBUG] Starting mic listening NOW')
                        else:
                            logging.info(f'[MIC DEBUG] No wait needed, audio already finished')
                    return comm_consts.KEY_REPLYTYPE_PLAYERTALK, None

    @utils.time_it
    def process_player_input(self, player_text: str) -> tuple[str, bool, Sentence|None]:
        """Submit the input of the player to the conversation

        Args:
            player_text (str): The input text / voice transcribe of what the player character is supposed to say. Can be empty if mic input has not yet been parsed

        Returns:
            tuple[str, bool]: Returns a tuple consisting of updated player text (if using mic input) and whether or not in-game events need to be refreshed (depending on how much time has passed)
        """
        player_character = self.__context.npcs_in_conversation.get_player_character()
        if not player_character:
            return '', False, None # If there is no player in the conversation, exit here
        
        events_need_updating: bool = False

        with self.__generation_start_lock: #This lock makes sure no new generation by the LLM is started while we clear this
            self.__stop_generation() # Stop generation of additional sentences right now
            self.__sentences.clear() # Clear any remaining sentences from the list

            # If the player's input does not already exist, parse mic input if mic is enabled
            if self.__mic_input and len(player_text) == 0:
                player_text = None
                logging.info(f'[MIC DEBUG] process_player_input: is_listening={self.__stt.is_listening}, allow_mic_input={self.__allow_mic_input}, allow_interruption={self.__allow_interruption}')
                
                if not self.__allow_mic_input:
                    # Mic input is disabled, don't process anything
                    return '', False, None
                
                if not self.__stt.is_listening:
                    # Start listening for the first time
                    # Wait for NPC's audio to finish playing to avoid mic picking up speaker audio
                    time_elapsed = time.time() - self.last_sentence_start_time
                    remaining_audio_time = self.last_sentence_audio_length - time_elapsed
                    logging.info(f'[MIC DEBUG] last_sentence_audio_length={round(self.last_sentence_audio_length, 2)}s, time_elapsed={round(time_elapsed, 2)}s, remaining={round(remaining_audio_time, 2)}s')
                    if remaining_audio_time > 0:
                        logging.info(f'[MIC DEBUG] Waiting {round(remaining_audio_time, 1)} seconds for NPC audio to finish before listening for player input')
                        time.sleep(remaining_audio_time)
                    else:
                        logging.info(f'[MIC DEBUG] No wait needed, audio already finished')
                    
                    logging.info(f'[MIC DEBUG] Starting mic listening NOW')
                    self.__stt.start_listening(self.__get_mic_prompt())
                
                # Wait for transcription with timeout (whether we just started or mic was already listening)
                logging.info(f'[MIC DEBUG] Waiting for transcription (timeout={self.__events_refresh_time}s)...')
                player_text = self.__stt.get_latest_transcription(timeout=self.__events_refresh_time)
                
                # If timeout occurred (player_text is None), need to update events
                if player_text is None:
                    events_need_updating = True
                    logging.debug('Transcription timeout - updating game events...')
                    return '', events_need_updating, None
                
                # Stop listening once input has been detected to give the NPC a chance to speak
                # This also needs to apply when interruptions are allowed, 
                # otherwise the player could constantly speak over the NPC and never hear a response
                logging.info(f'[MIC DEBUG] Got transcription, stopping mic')
                self.__stt.stop_listening()
            
            new_message: UserMessage = UserMessage(self.__context.config, player_text, player_character.name, False)
            new_message.is_multi_npc_message = self.__context.npcs_in_conversation.contains_multiple_npcs()
            new_message = self.update_game_events(new_message)
            self.__messages.add_message(new_message)
            player_voiceline = self.__get_player_voiceline(player_character, player_text)
            text = new_message.text
            logging.log(23, f"Text passed to NPC: {text}")
            
            # Log transcript with Whisper info
            logging.info(f"[LLM DEBUG] Transcript: {player_text}")
            ClientBase._write_debug("")
            ClientBase._write_debug("=" * 80)
            ClientBase._write_debug(f"PLAYER TRANSCRIPT")
            ClientBase._write_debug("=" * 80)
            ClientBase._write_debug(f"Text: {player_text}")
            if self.__stt:
                ClientBase._write_debug(f"Whisper prompt: {self.__stt.prompt if self.__stt.prompt else 'none'}")
            ClientBase._write_debug("")

        ejected_npc = self.__does_dismiss_npc_from_conversation(text)
        if ejected_npc:
            self.__prepare_eject_npc_from_conversation(ejected_npc)
        elif self.__has_conversation_ended(text):
            new_message.is_system_generated_message = True # Flag message containing goodbye as a system message to exclude from summary
            self.initiate_end_sequence()
        else:
            self.__start_generating_npc_sentences()

        return player_text, events_need_updating, player_voiceline

    def __get_mic_prompt(self) -> str:
        """Generate a context-aware prompt for Whisper transcription.
        
        Whisper works best with a simple vocabulary list under 900 chars (224 tokens).
        No speaker labels, no quotes, no conversation history - just comma-separated terms.
        """
        config = self.__context.config
        prompt_names = self.__context.npcs_in_conversation.get_all_prompt_names(include_player=False)
        npc_name = prompt_names[0] if prompt_names else "NPC"
        
        # Use dynamic vocab if available (already includes static + conversation terms)
        # Otherwise fall back to static vocab from config
        if self.__dynamic_vocab:
            vocab = self.__dynamic_vocab
        else:
            # Static vocab from config (only used before first LLM response)
            vocab = config.stt_prompt
        
        # Build final prompt: NPC name, location, vocabulary
        prompt = f"{npc_name}, {self.__context.location}. {vocab}"
        
        # Ensure under Whisper's limit (~224 tokens)
        if len(prompt) > self.WHISPER_PROMPT_MAX_CHARS:
            prompt = prompt[:self.WHISPER_PROMPT_MAX_CHARS].rsplit(",", 1)[0]
        
        return prompt
    
    def update_dynamic_vocab(self):
        """Update dynamic vocabulary in background thread.
        
        Extracts key terms from conversation context to improve Whisper recognition.
        Called after full LLM response is complete.
        """
        Thread(target=self.__extract_dynamic_vocab, daemon=True).start()
    
    def __extract_dynamic_vocab(self):
        """Use LLM to combine static vocab with conversation-specific terms."""
        try:
            # Get recent conversation for context
            recent_messages = self.__messages.get_last_n_messages(6)
            conversation_text = ""
            for msg in recent_messages:
                if isinstance(msg, SystemMessage):
                    continue
                content = msg.get_formatted_content() if isinstance(msg, AssistantMessage) else msg.text
                if content:
                    conversation_text += f"{content}\n"
            
            if not conversation_text.strip():
                return
            
            # Get static vocab from config
            static_vocab = self.__context.config.stt_prompt
            
            # Add NPC names and location
            npc_names = self.__context.npcs_in_conversation.get_all_prompt_names(include_player=False)
            context_terms = ", ".join(npc_names) + ", " + self.__context.location
            
            # Build prompt: combine existing vocab with conversation
            prompt = f"""
            Combine this vocabulary with terms from the conversation.
            Keep important existing terms, add new names/locations/items from conversation.
            Return ONLY comma-separated terms. Max 40 total.

            Current vocab: {context_terms}, {static_vocab}

            Conversation:
            {conversation_text}

            Combined vocab:"""
                                    
            # Log to debug file
            ClientBase._write_debug("")
            ClientBase._write_debug("=" * 80)
            ClientBase._write_debug("DYNAMIC VOCAB EXTRACTION (function_client)")
            ClientBase._write_debug("=" * 80)
            ClientBase._write_debug(f"Prompt: {prompt[:500]}...")
            
            # Use function_client (smaller/faster model) if available
            client = self.__llm_client.function_client or self.__llm_client
            vocab_message = UserMessage(self.__context.config, prompt, "system", True)
            response = client.request_call(vocab_message)
            
            if response:
                self.__dynamic_vocab = response.strip().replace("\n", ", ")
                ClientBase._write_debug(f"Response: {self.__dynamic_vocab}")
                ClientBase._write_debug("")
                logging.debug(f"LLM vocab: {self.__dynamic_vocab[:100]}...")
            
        except Exception as e:
            logging.warning(f"Failed to generate dynamic vocab: {e}")
    
    @utils.time_it
    def __get_player_voiceline(self, player_character: Character | None, player_text: str) -> Sentence | None:
        """Synthesizes the player's input if player voice input is enabled, or else returns None
        """
        player_character_voiced_sentence: Sentence | None = None
        if self.__should_voice_player_input(player_character):
            player_character_voiced_sentence = self.__output_manager.generate_sentence(SentenceContent(player_character, player_text, SentenceTypeEnum.SPEECH, False))
            if player_character_voiced_sentence.error_message:
                player_message_content: SentenceContent = SentenceContent(player_character, player_text, SentenceTypeEnum.SPEECH, False)
                player_character_voiced_sentence = Sentence(player_message_content, "" , 2.0)

        return player_character_voiced_sentence

    @utils.time_it
    def update_context(self, location: str | None, time: int, custom_ingame_events: list[str] | None, weather: str | None, npcs_nearby: list[dict[str, Any]] | None, custom_context_values: dict[str, Any] | None, config_settings: dict[str, Any] | None):
        """Updates the context with a new set of values

        Args:
            location (str): the location the characters are currently in
            time (int): the current ingame time
            custom_ingame_events (list[str]): a list of events that happend since the last update
            custom_context_values (dict[str, Any]): the current set of context values
        """
        self.__context.update_context(location, time, custom_ingame_events, weather, npcs_nearby, custom_context_values, config_settings)
        if self.__context.have_actors_changed:
            self.__update_conversation_type()
            self.__context.have_actors_changed = False

    @utils.time_it
    def __update_conversation_type(self):
        """This changes between pc_to_npc, multi_npc and radiant conversation_types based on the current state of the context
        """
        # If the conversation can proceed for the first time, it starts and we add the system_message with the prompt
        if not self.__has_already_ended:
            self.__stop_generation()
            self.__sentences.clear()
            
            if not self.__context.npcs_in_conversation.contains_player_character():
                self.__conversation_type = radiant(self.__context.config)
            elif self.__context.npcs_in_conversation.active_character_count() >= 3:
                self.__conversation_type = multi_npc(self.__context.config)
            else:
                self.__conversation_type = pc_to_npc(self.__context.config)

            new_prompt = self.__conversation_type.generate_prompt(self.__context)        
            if len(self.__messages) == 0:
                self.__messages: message_thread = message_thread(self.__context.config, new_prompt)
            else:
                self.__conversation_type.adjust_existing_message_thread(new_prompt, self.__messages)
                self.__messages.reload_message_thread(new_prompt, self.__llm_client.is_too_long, self.TOKEN_LIMIT_RELOAD_MESSAGES)

    @utils.time_it
    def update_game_events(self, message: UserMessage) -> UserMessage:
        """Add in-game events to player's response"""

        all_ingame_events = self.__context.get_context_ingame_events()
        if self.__is_player_interrupting:
            all_ingame_events.append('Interrupting...')
            self.__is_player_interrupting = False
        
        # Filter and merge events before sending to LLM
        filtered_events = self.__filter_and_merge_events(all_ingame_events)
        
        max_events = min(len(filtered_events), self.__context.config.max_count_events)
        message.add_event(filtered_events[-max_events:])
        self.__context.clear_context_ingame_events()        

        if message.count_ingame_events() > 0:            
            logging.log(28, f'In-game events since previous exchange:\n{message.get_ingame_events_text()}')

        return message
    
    def __filter_and_merge_events(self, events: list[str]) -> list[str]:
        """Filter out minor events and merge repeated events within time window
        
        Args:
            events: Raw list of in-game events (ordered chronologically)
            
        Returns:
            Filtered and merged list of events
        """
        if not events:
            return []
        
        # Keywords for events to filter out (minor/irrelevant events)
        minor_event_keywords = [
            'picked up', 'dropped', 'equipped', 'unequipped'
        ]
        
        # Keywords for important items/events to keep even if they match minor keywords
        important_keywords = [
            'weapon', 'armor', 'quest', 'key', 'holotape', 'note',
            'attacking', 'attacked', 'enemy', 'combat', 'died', 'killed',
            'entered', 'left', 'arrived', 'location'
        ]
        
        # Filter out minor events
        filtered_events = []
        for event in events:
            event_lower = event.lower()
            is_minor = any(keyword in event_lower for keyword in minor_event_keywords)
            is_important = any(keyword in event_lower for keyword in important_keywords)
            
            if not is_minor or is_important:
                filtered_events.append(event)
        
        # Smart merging: merge consecutive identical events, keep separated ones
        # Events are chronological, so we process them in order
        merged_events = []
        i = 0
        while i < len(filtered_events):
            current_event = filtered_events[i]
            count = 1
            
            # Count consecutive identical events (within the time window)
            j = i + 1
            while j < len(filtered_events) and filtered_events[j] == current_event:
                count += 1
                j += 1
            
            # Add event (with count if repeated consecutively)
            if count > 1:
                merged_events.append(f"{current_event} (x{count})")
            else:
                merged_events.append(current_event)
            
            i = j  # Skip to next different event
        
        return merged_events

    @utils.time_it
    def retrieve_sentence_from_queue(self) -> Sentence | None:
        """Retrieves the next sentence from the queue.
        If there is a sentence, adds the sentence to the last assistant_message of the message_thread.
        If the last message is not an assistant_message, a new one will be added.

        Returns:
            sentence | None: The next sentence from the queue or None if the queue is empty
        """
        next_sentence: Sentence | None = self.__sentences.get_next_sentence() #This is a blocking call. Execution will wait here until queue is filled again
        if not next_sentence:
            return None
        
        if not next_sentence.is_system_generated_sentence and not next_sentence.speaker.is_player_character:
            last_message = self.__messages.get_last_message()
            if not isinstance(last_message, AssistantMessage):
                last_message = AssistantMessage(self.__context.config)
                last_message.is_multi_npc_message = self.__context.npcs_in_conversation.contains_multiple_npcs()
                self.__messages.add_message(last_message)
            last_message.add_sentence(next_sentence)
        return next_sentence
   
    @utils.time_it
    def initiate_end_sequence(self):
        """Replaces all remaining sentences with a "goodbye" sentence that also prompts the game to request a stop to the conversation using an action
        """
        if not self.__has_already_ended:
            config = self.__context.config            
            self.__stop_generation()
            self.__sentences.clear()
            if self.__stt:
                self.__stt.stop_listening()
                self.__allow_mic_input = False
            # say goodbyes
            npc = self.__context.npcs_in_conversation.last_added_character
            if npc:
                goodbye_sentence = self.__output_manager.generate_sentence(SentenceContent(npc, config.goodbye_npc_response, SentenceTypeEnum.SPEECH, True))
                if goodbye_sentence:
                    goodbye_sentence.actions.append({'identifier': comm_consts.ACTION_ENDCONVERSATION})
                    self.__sentences.put(goodbye_sentence)
                    
    @utils.time_it
    def contains_character(self, ref_id: str) -> bool:
        for actor in self.__context.npcs_in_conversation.get_all_characters():
            if actor.ref_id == ref_id:
                return True
        return False
    
    @utils.time_it
    def get_character(self, ref_id: str) -> Character | None:
        for actor in self.__context.npcs_in_conversation.get_all_characters():
            if actor.ref_id == ref_id:
                return actor
        return None

    @utils.time_it
    def end(self):
        """Ends a conversation
        """
        self.__has_already_ended = True
        self.__stop_generation()
        self.__sentences.clear()
        self.__save_conversation(is_reload=False)
    
    @utils.time_it
    def __start_generating_npc_sentences(self):
        """Starts a background Thread to generate sentences into the SentenceQueue"""    
        with self.__generation_start_lock:
            if not self.__generation_thread:
                self.__sentences.is_more_to_come = True
                # Generate tools if advanced actions are enabled
                tools = None
                if self.context.config.advanced_actions_enabled:
                    tools = FunctionManager.generate_context_aware_tools(self.__context)
                self.__generation_thread = Thread(None, self.__output_manager.generate_response, None, [self.__messages, self.__context.npcs_in_conversation, self.__sentences, self.context.config.actions, tools]).start()

    @utils.time_it
    def __stop_generation(self):
        """Stops the current generation of sentences if there is one
        """
        self.__output_manager.stop_generation()
        while self.__generation_thread and self.__generation_thread.is_alive():
            time.sleep(0.1)
        self.__generation_thread = None

    @utils.time_it
    def __prepare_eject_npc_from_conversation(self, npc: Character):
        if not self.__has_already_ended:            
            self.__stop_generation()
            self.__sentences.clear()            
            # say goodbye
            goodbye_sentence = self.__output_manager.generate_sentence(SentenceContent(npc, self.__context.config.goodbye_npc_response, SentenceTypeEnum.SPEECH, False))
            if goodbye_sentence:
                goodbye_sentence.actions.append({'identifier':comm_consts.ACTION_REMOVECHARACTER})
                self.__sentences.put(goodbye_sentence)        

    @utils.time_it
    def __save_conversation(self, is_reload: bool):
        """Saves conversation log and state for each NPC in the conversation"""
        self.__save_conversations_for_characters(self.__context.npcs_in_conversation.get_all_characters(), is_reload)

    @utils.time_it
    def __save_conversations_for_characters(self, characters_to_save_for: list[Character], is_reload: bool):
        characters_object = Characters()
        for npc in characters_to_save_for:
            if not npc.is_player_character:
                characters_object.add_or_update_character(npc)
                conversation_log.save_conversation_log(npc, self.__messages.transform_to_openai_messages(self.__messages.get_talk_only()), self.__context.world_id)
        self.__rememberer.save_conversation_state(self.__messages, characters_object, self.__context.world_id, is_reload)

    @utils.time_it
    def __initiate_reload_conversation(self):
        """Places a "gather thoughts" sentence add the front of the queue that also prompts the game to request a reload of the conversation using an action"""
        latest_npc = self.__context.npcs_in_conversation.last_added_character
        if not latest_npc: 
            self.initiate_end_sequence()
            return
        
        # Play gather thoughts
        collecting_thoughts_text = self.__context.config.collecting_thoughts_npc_response
        collecting_thoughts_sentence = self.__output_manager.generate_sentence(SentenceContent(latest_npc, collecting_thoughts_text, SentenceTypeEnum.SPEECH, True))
        if collecting_thoughts_sentence:
            collecting_thoughts_sentence.actions.append({'identifier': comm_consts.ACTION_RELOADCONVERSATION})
            self.__sentences.put_at_front(collecting_thoughts_sentence)
    
    @utils.time_it
    def reload_conversation(self):
        """Reloads the conversation
        """
        self.__save_conversation(is_reload=True)
        # Reload
        new_prompt = self.__conversation_type.generate_prompt(self.__context)
        self.__messages.reload_message_thread(new_prompt, self.__llm_client.is_too_long, self.TOKEN_LIMIT_RELOAD_MESSAGES)

    @utils.time_it
    def __has_conversation_ended(self, last_user_text: str) -> bool:
        """Checks if the last player text has ended the conversation

        Args:
            last_user_text (str): the text to check

        Returns:
            bool: true if the conversation has ended, false otherwise
        """
        # transcriber = self.__stt
        config = self.__context.config
        transcript_cleaned = utils.clean_text(last_user_text)

        # check if user is ending conversation
        return Transcriber.activation_name_exists(transcript_cleaned, self.__end_conversation_keywords)

    @utils.time_it
    def __does_dismiss_npc_from_conversation(self, last_user_text: str) -> Character | None:
        """Checks if the last player text dismisses an NPC from the conversation

        Args:
            last_user_text (str): the text to check

        Returns:
            bool: true if the conversation has ended, false otherwise
        """
        transcript_cleaned = utils.clean_text(last_user_text)

        words = transcript_cleaned.split()
        for i, word in enumerate(words):
            if word in self.__end_conversation_keywords:
                if i < (len(words) - 1):
                    next_word = words[i + 1]
                    for npc_name in self.__context.npcs_in_conversation.get_all_names():
                        if next_word in npc_name.lower().split():
                            return self.__context.npcs_in_conversation.get_character_by_name(npc_name)
        return None
    
    @utils.time_it
    def __should_voice_player_input(self, player_character: Character) -> bool:
        game_value: Any = player_character.get_custom_character_value(comm_consts.KEY_ACTOR_PC_VOICEPLAYERINPUT)
        if game_value == None:
            return self.__context.config.voice_player_input
        return game_value