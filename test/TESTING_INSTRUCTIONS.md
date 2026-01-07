# WebSocket Voice Streaming Testing Instructions

## Overview
This document provides step-by-step instructions for testing the WebSocket voice streaming stack to confirm end-to-end connectivity before integrating the AudioWorklet client.

## Test Files Created
1. **`minimal_working_server.py`** - Lightweight voice server for connectivity testing
2. **`test_pcm16_frames.py`** - Comprehensive test script for PCM16 JSON frame compliance
3. **`test_minimal_ws.py`** - Simple WebSocket connectivity test
4. **`test_speech_synthesis.py`** - Speech synthesis test for ASR verification

## Step-by-Step Testing Procedure

### Step 1: Start the Test Server
```bash
cd /Users/MAC/Downloads/voice/test

# Kill any existing voice servers
pkill -f "python.*voice.*server" || true

# Start the minimal working server
python3 minimal_working_server.py
```

**Expected Output:**
```
INFO:__main__:🚀 Starting minimal working voice server on port 8000...
INFO:     Started server process [XXXXX]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

### Step 2: Verify Server Health
In a new terminal:
```bash
curl http://localhost:8000/health
```

**Expected Output:**
```json
{
  "status": "ok",
  "models_ready": false,
  "timestamp": 1755433332460
}
```

### Step 3: Run Basic WebSocket Connectivity Test
```bash
python3 test_minimal_ws.py
```

**Expected Output:**
```
🔌 Connecting to ws://localhost:8000/voice?token=test_token&profile=cpu...
✅ WebSocket connected!
📤 Sent start message
📥 Received: {'type': 'ready', 'message': 'Minimal server ready', 'timestamp': 1755433332460}
📤 Sent EOS
📥 Received: {'type': 'finalized', 'message': 'Minimal test completed', 'timestamp': 1755433332470}
✅ WebSocket test completed successfully!
```

### Step 4: Run Comprehensive PCM16 JSON Frame Test
```bash
python3 test_pcm16_frames.py
```

**Expected Results:**
- ✅ WebSocket Connection: SUCCESS
- ✅ Handshake (start/ready): SUCCESS  
- ✅ Chunks Sent: 100/100
- ✅ EOS Sent: SUCCESS
- ✅ PCM16 schema compliance: SUCCESS
- ✅ SER processing: SUCCESS (test responses)
- ⚠️ ASR processing: May be ❌ (minimal server uses basic stubs)
- ✅ Stream finalization: SUCCESS

### Step 5: Test with Enhanced Server (Optional)
If you want to test real ASR/SER capabilities:

```bash
# Stop minimal server (Ctrl+C)
# Start enhanced server
python3 enhanced_voice_server.py
```

Wait for models to load, then:
```bash
python3 test_speech_synthesis.py
```

## Test Log Analysis

### Client-Side Logs
The test scripts create detailed logs in:
- `/Users/MAC/Downloads/voice/test/test_pcm16_frames.log`

### Server-Side Logs
Monitor server console output for:
- WebSocket connection events: `✅ WebSocket connected: conn_XXXXX`
- Audio chunk processing: `📥 Audio chunk: XXX chars base64`
- VAD processing: `🎙️ VAD: is_speech=True, confidence=0.XXX`
- ASR results: `📤 ASR: 'transcribed text' (partial/final)`
- SER results: `📤 SER: emotion_name (confidence)`
- Stream finalization: `📤 Sent finalization acknowledgment`

## Expected Schema Validation

### Outbound Messages (Client → Server)
1. **Start Handshake:**
   ```json
   {
     "type": "start",
     "asr": true,
     "ser": true,
     "interim": true,
     "sampleRate": 16000
   }
   ```

2. **Audio Chunks:**
   ```json
   {
     "type": "audio_chunk",
     "seq": 1,
     "pcm16": "base64_encoded_pcm16_data",
     "samples": 320,
     "duration": 20.0
   }
   ```

3. **End of Stream:**
   ```json
   {
     "type": "eos"
   }
   ```

### Inbound Messages (Server → Client)
1. **Ready Response:**
   ```json
   {
     "type": "ready",
     "message": "Ready to receive audio",
     "timestamp": 1755433332460
   }
   ```

2. **ASR Results:**
   ```json
   {
     "type": "asr",
     "text": "transcribed text",
     "partial": true/false,
     "timestamp": 1755433332460
   }
   ```

3. **SER Results:**
   ```json
   {
     "type": "ser",
     "emotion": "happy",
     "confidence": 0.85,
     "timestamp": 1755433332460
   }
   ```

4. **Finalized:**
   ```json
   {
     "type": "finalized",
     "message": "Stream processing completed",
     "timestamp": 1755433332460
   }
   ```

## Troubleshooting

### Connection Refused
- **Symptom:** `[Errno 61] Connect call failed`
- **Solution:** Ensure server is running on port 8000
- **Check:** `lsof -i :8000` should show Python process

### Server Timeout/Hanging
- **Symptom:** Server starts but doesn't respond to requests
- **Solution:** Use `minimal_working_server.py` instead of `enhanced_voice_server.py`
- **Cause:** Model loading can block the server

### Invalid JSON Errors
- **Symptom:** Server returns JSON decode errors
- **Solution:** Check that test scripts are sending valid JSON
- **Debug:** Add `logger.debug(f"Raw message: {data}")` to server

### Schema Validation Failures
- **Symptom:** Server doesn't recognize message types
- **Solution:** Verify message format matches expected schema
- **Check:** Ensure `"type"` field is present and correct

## Success Criteria

Before proceeding with AudioWorklet integration, confirm:

1. ✅ WebSocket connects successfully to `ws://localhost:8000/voice`
2. ✅ Start/ready handshake completes
3. ✅ PCM16 JSON frames are accepted without errors
4. ✅ Server responds with SER messages for each chunk
5. ✅ EOS triggers finalization response
6. ✅ No connection timeouts or dropped connections
7. ✅ All messages follow exact schema format

## Next Steps

Once all tests pass:

1. **Integrate AudioWorklet:** Update `capture.ts` to use confirmed WebSocket endpoint
2. **Schema Compliance:** Ensure AudioWorklet uses exact JSON format validated here
3. **Error Handling:** Add robust error handling based on test scenarios
4. **Performance:** Monitor for memory leaks or connection issues under load

## Log Files

- **Client Logs:** `/Users/MAC/Downloads/voice/test/test_pcm16_frames.log`
- **Server Logs:** Console output from running server
- **Test Results:** Stored in test script output

All test scripts include comprehensive logging with timestamps and detailed status information.