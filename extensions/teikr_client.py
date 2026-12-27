import hashlib
import os
import queue
import sys
import threading
import time
from multiprocessing.connection import Client

from Weidr.image.image_data_extractor import image_data_extractor
from Weidr.utils.config import config
from Weidr.utils.constants import ImageGenerationType
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.repo_paths import is_compiled
from Weidr.utils.translations import _
logger = get_logger("teikr_client")

#: Name this application reports to Teikr. Shown there as the origin of any
#: run this client starts, in the progress label and the runs window.
CLIENT_NAME = "weidr"

#: Teikr bounds an id it receives to 64 characters; anything past that is
#: cut there rather than here, where it would go unnoticed.
MAX_CLIENT_ID_LEN = 64


def _default_client_id() -> str:
    """A name for this client that is stable across restarts.

    Teikr can only fall back to the peer host, and both ends of a loopback
    connection share one address -- so an id that is not sent is an origin that
    says nothing. Sending one is what makes that fallback irrelevant.

    An explicit ``teikr_client_id`` in config wins. Otherwise the name is
    qualified by a digest of this install's root, so a second copy on the same
    machine reports something different while a restart of this one reports the
    same thing it did before. The PID is deliberately not part of it: a request
    staged by one session can be promoted in the next, and it should still be
    attributed to the same client when it is.
    """
    configured = getattr(config, "teikr_client_id", None)
    if configured:
        return str(configured).strip()[:MAX_CLIENT_ID_LEN]
    # A onefile build runs from an unpack folder that is new per build; the
    # executable's own location stays put across rebuilds.
    root = os.path.dirname(os.path.abspath(sys.argv[0] if is_compiled() else __file__))
    digest = hashlib.sha1(root.encode("utf-8", "replace")).hexdigest()[:8]
    return f"{CLIENT_NAME}-{digest}"[:MAX_CLIENT_ID_LEN]


class TeikrClient:
    COMMAND_CLOSE_SERVER = 'close server'
    COMMAND_CLOSE_CONNECTION = 'close connection'
    COMMAND_VALIDATE = 'validate'

    def __init__(self, host='localhost', port=config.teikr_client_port, client_id=None):
        self._host = host
        self._port = port
        self._conn = None
        # Resolved once per client rather than per message: it must not change
        # between the request that stages a run and the promotion that runs it.
        self._client_id = client_id or _default_client_id()
        self._request_queue = queue.Queue()
        self._worker_thread = None
        self._shutdown = False
        self._worker_lock = threading.Lock()

    def start(self, max_retries: int = 1, retry_delay: float = 0.5) -> None:
        """Connect to the Teikr server, retrying on ConnectionRefusedError.

        Retries handle the case where the server is still starting up or is
        briefly unavailable after a crash.  Non-connection errors are raised
        immediately without retrying.
        """
        last_error: Exception | None = None
        for attempt in range(max_retries):
            try:
                self._conn = Client(
                    (self._host, self._port),
                    authkey=str.encode(config.teikr_client_password),
                )
                logger.debug("Started Teikr Client")
                return
            except ConnectionRefusedError as e:
                last_error = e
                if attempt < max_retries - 1:
                    logger.warning(
                        _("Teikr connection refused (attempt {0}/{1}), retrying in {2}s...").format(attempt + 1, max_retries, retry_delay)
                    )
                    time.sleep(retry_delay)
            except Exception as e:
                logger.error(_("Failed to connect to Teikr: {0}").format(e))
                raise
        logger.error(
            _("Failed to connect to Teikr after {0} attempts: {1}").format(max_retries, last_error)
        )
        raise last_error

    def send(self, msg):
        # Attached here rather than at each command so no message can go out
        # anonymous, including any command added later. The server treats the
        # field as optional and sticky for the connection, but this client opens
        # a fresh connection per operation, so the first message of every one
        # has to carry it. A copy, so a caller's dict is not mutated behind it.
        if isinstance(msg, dict) and 'client_id' not in msg:
            msg = {**msg, 'client_id': self._client_id}
        if config.debug:
            logger.debug(f"Sending {msg} to Teikr")
        self._conn.send(msg)
        return self._conn.recv()

    def close(self):
        try:
            self._conn.send(TeikrClient.COMMAND_CLOSE_CONNECTION)
            self._conn.close()
            self._conn = None
            logger.debug("Closed Teikr Client")
        except Exception as e:
            logger.error(_("Failed to close Teikr Client: {0}").format(e))
            raise e

    def validate_connection(self):
        try:
            resp = self.send(TeikrClient.COMMAND_VALIDATE)
            if resp != 'valid':
                self.close()
                raise Exception(f'Teikr connection failed validation: {resp}')
        except Exception as e:
            self.close()
            raise Exception(f'Failed to connect to Teikr: {e}')

    @staticmethod
    def is_reachable() -> bool:
        """Return True if the Teikr server is up and responds to a validate command.

        Opens a fresh connection, sends the validate command, and closes cleanly.
        Never raises; all failures return False.
        """
        client = TeikrClient()
        try:
            client.start(max_retries=1)
            client.validate_connection()
            client.close()
            return True
        except Exception:
            return False

    def validate_image_for_type(self, _type, base_image):
        if _type == ImageGenerationType.REDO_PROMPT:
            prompt, software_type = image_data_extractor.extract_prompt(base_image)
            if prompt is None:
                self.close()
                raise Exception(_('Image does not contain a prompt to redo!'))

    def _start_worker(self):
        """Start the worker thread that processes queued requests (lazy initialization)."""
        with self._worker_lock:
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._shutdown = False
                self._worker_thread = threading.Thread(target=self._process_queue, daemon=True)
                self._worker_thread.start()

    def _process_queue(self):
        """Worker thread that processes requests from the queue one at a time."""
        while not self._shutdown:
            try:
                # Get request from queue with timeout to allow checking shutdown flag
                request = self._request_queue.get(timeout=1.0)
                if request is None:  # Shutdown signal
                    break
                
                request_type, args, result_container, condition = request
                
                try:
                    if request_type == 'run':
                        result = self._run_internal(*args)
                        result_container['result'] = result
                    elif request_type == 'run_on_directory':
                        result = self._run_on_directory_internal(*args)
                        result_container['result'] = result
                except Exception as e:
                    result_container['exception'] = e
                
                result_container['done'] = True
                with condition:
                    condition.notify()
                
                self._request_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(_("Error in worker thread: {0}").format(e))

    def _run_internal(
        self,
        _type,
        base_image,
        append=False,
        positive_prompt=None,
        negative_prompt=None,
        edit_suffix=None,
        target_dir=None,
    ):
        """Internal method that performs the actual run operation."""
        if not isinstance(_type, ImageGenerationType):
            raise TypeError(f'{_type} is not a valid ImageGenerationType')
        self.start()
        self.validate_image_for_type(_type, base_image)
        self.validate_connection()
        try:
            args = {'image': base_image, 'append': append}
            if positive_prompt is not None:
                args['positive_prompt'] = positive_prompt
            if negative_prompt is not None:
                args['negative_prompt'] = negative_prompt
            if edit_suffix is not None:
                args['edit_suffix'] = edit_suffix
            if target_dir is not None:
                args['target_dir'] = target_dir
            command  = {'command': 'run', 'type': _type.value, 'args': args}
            resp = self.send(command)
            if "error" in resp:
                self.close()
                raise Exception(f'Teikr failed to start run {_type} on file {base_image}\n{resp["error"]}: {resp["data"]}')
            logger.info(_("Teikr started run {0} on file {1}").format(_type, base_image))
            self.close()
            return resp['data'] if "data" in resp else None
        except Exception as e:
            try:
                self.close()
            except Exception as e2:
               pass
            raise Exception(f'Failed to start run on Teikr: {e}')

    def run(
        self,
        _type,
        base_image,
        append=False,
        positive_prompt=None,
        negative_prompt=None,
        edit_suffix=None,
        target_dir=None,
    ):
        """Queue a run request and wait for it to complete."""
        self._start_worker()  # Lazy initialization
        result_container = {'done': False, 'result': None, 'exception': None}
        condition = threading.Condition()
        self._request_queue.put(
            (
                'run',
                (_type, base_image, append, positive_prompt, negative_prompt, edit_suffix, target_dir),
                result_container,
                condition,
            )
        )
        
        # Wait for completion
        with condition:
            while not result_container['done']:
                condition.wait()
        
        if result_container['exception'] is not None:
            raise result_container['exception']
        
        return result_container['result']

    def _run_on_directory_internal(self, _type, directory_path, append=False):
        """Internal method that performs the actual run_on_directory operation."""
        if not isinstance(_type, ImageGenerationType):
            raise TypeError(f'{_type} is not a valid ImageGenerationType')
        self.start()
        try:
            # Skip image validation as requested - directly send command
            self.validate_connection()
            command = {'command': 'run', 'type': _type.value,
                      'args': {'image': directory_path, 'append': append}}
            resp = self.send(command)
            if "error" in resp:
                self.close()
                raise Exception(f'Teikr failed to start run {_type} on directory {directory_path}\n{resp["error"]}: {resp["data"]}')
            logger.info(_("Teikr started run {0} on directory {1}").format(_type, directory_path))
            self.close()
            return resp['data'] if "data" in resp else None
        except Exception as e:
            try:
                self.close()
            except Exception:
                pass
            raise Exception(f'Failed to start run on Teikr: {e}')

    def run_on_directory(self, _type, directory_path, append=False):
        """
        Run image generation on a directory path, skipping image validation.
        Queue the request and wait for it to complete.
        """
        self._start_worker()  # Lazy initialization
        result_container = {'done': False, 'result': None, 'exception': None}
        condition = threading.Condition()
        self._request_queue.put(('run_on_directory', (_type, directory_path, append), result_container, condition))
        
        # Wait for completion
        with condition:
            while not result_container['done']:
                condition.wait()
        
        if result_container['exception'] is not None:
            raise result_container['exception']
        
        return result_container['result']

    def run_batch(self, _type, requests: list[dict]) -> int:
        """Send all requests as a single blob; the server enqueues and acks immediately.

        *requests* is a list of args dicts (must include at least ``image``).
        All requests share the same generation type.
        Returns the number of items the server confirmed as queued.
        """
        if not requests:
            return 0
        if not isinstance(_type, ImageGenerationType):
            raise TypeError(f'{_type} is not a valid ImageGenerationType')
        self.start()
        try:
            self.validate_connection()
            batch = [
                {'type': _type.value, 'args': args}
                for args in requests
            ]
            resp = self.send({'command': 'run_batch', 'requests': batch})
            if 'error' in resp:
                raise Exception(
                    f'Teikr batch error: {resp["error"]}: {resp.get("data")}'
                )
            count = resp.get('count', len(requests))
            if config.debug:
                from collections import defaultdict
                by_image = defaultdict(list)
                for args in requests:
                    by_image[args.get('image', '?')].append(args.get('edit_suffix', ''))
                lines = "\n".join(
                    f"  {img}  [{', '.join(s for s in suffixes if s)}]"
                    for img, suffixes in by_image.items()
                )
                logger.info("Teikr queued %d %s request(s):\n%s", count, _type.value, lines)
            else:
                logger.info(_("Teikr queued {0} batch generation request(s)").format(count))
            return count
        finally:
            self.close()

    def stop(self):
        """Stop the worker thread and close the connection."""
        self._shutdown = True
        self._request_queue.put(None)  # Signal shutdown
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)
        if self._conn is not None:
            try:
                self._conn.send(TeikrClient.COMMAND_CLOSE_SERVER)
                self._conn.close()
            except Exception:
                pass

