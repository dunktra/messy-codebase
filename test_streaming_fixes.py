#!/usr/bin/env python3
"""
Test script to verify streaming fixes for real-time ASR/SER.
"""
import asyncio
import websockets
import json
import base64
import numpy as np
import time
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class StreamingTestClient:
    def __init__(self, uri="ws://localhost:8001/voice?token=dev_token_12345&profile=cpu"):
        self.uri = uri
        self.websocket = None
        self.seq = 0
        self.stats = {
            "chunks_sent": 0,
            "asr_received": 0,
            "ser_received": 0,
            "interim_received": 0
        }
        
    async def connect(self):
        """Connect to WebSocket server."""
        logger.info(f"🔗 Connecting to {self.uri}")
        self.websocket = await websockets.connect(self.uri)
        logger.info("✅ Connected to WebSocket")
        
        # Send start message with both ASR and SER enabled
        start_message = {
            "type": "start",
            "enable_asr": True,
            "enable_ser": True,
            "sampleRate": 16000,
            "interim": True
        }
        
        await self.websocket.send(json.dumps(start_message))
        logger.info(f"📋 Sent start message: {start_message}")
        
        # Wait a moment for handshake acknowledgment
        logger.info("⏱️ Waiting for handshake acknowledgment...")
        await asyncio.sleep(1.0)
        
    async def send_audio_chunk(self, audio_data: np.ndarray):
        """Send a single audio chunk."""
        # Convert float32 to int16 PCM
        if audio_data.dtype == np.float32:
            pcm16 = (audio_data * 32767).astype(np.int16)
        else:
            pcm16 = audio_data.astype(np.int16)
            
        # Convert to little-endian bytes
        pcm_bytes = pcm16.tobytes()
        
        # Encode as base64
        pcm_b64 = base64.b64encode(pcm_bytes).decode('utf-8')
        
        # Create message
        message = {
            "type": "audio_chunk",
            "seq": self.seq,
            "pcm16": pcm_b64,
            "sampleRate": 16000,
            "timeMs": int(time.time() * 1000),
            "nchannels": 1
        }
        
        await self.websocket.send(json.dumps(message))
        self.seq += 1
        self.stats["chunks_sent"] += 1
        
        if self.seq % 50 == 0:
            logger.info(f"📡 Sent chunk {self.seq}")
            
    async def handle_messages(self):
        """Handle incoming messages from server."""
        try:
            async for message in self.websocket:
                data = json.loads(message)
                msg_type = data.get("type")
                
                if msg_type in ["asr_interim", "asr_result"]:
                    text = data.get("text", "")
                    partial = data.get("partial", False)
                    confidence = data.get("confidence", 0)
                    
                    if partial:
                        self.stats["interim_received"] += 1
                        logger.info(f"🎯 ASR(interim): '{text}' (conf: {confidence:.3f})")
                    else:
                        self.stats["asr_received"] += 1
                        logger.info(f"🎯 ASR(final): '{text}' (conf: {confidence:.3f})")
                        
                elif msg_type == "ser_result":
                    emotion = data.get("emotion", "unknown")
                    confidence = data.get("confidence", 0)
                    self.stats["ser_received"] += 1
                    logger.info(f"😊 SER: {emotion} (conf: {confidence:.3f})")
                    
                elif msg_type == "eos":
                    reason = data.get("reason", "")
                    stats = data.get("stats", {})
                    logger.info(f"🏁 EOS: {reason} - Server stats: {stats}")
                    break
                    
                elif msg_type == "error":
                    error_msg = data.get("message", "Unknown error")
                    logger.error(f"❌ Server error: {error_msg}")
                    
                elif msg_type == "status":
                    message_text = data.get("message", "")
                    details = data.get("details", {})
                    logger.info(f"📊 Status: {message_text} - {details}")
                    
                elif msg_type == "heartbeat":
                    server_stats = data.get("stats", {})
                    logger.debug(f"💓 Heartbeat: {server_stats}")
                    
                elif msg_type == "backpressure":
                    reason = data.get("reason", "")
                    queue_size = data.get("queueSize", 0)
                    logger.warning(f"🚨 Backpressure: {reason} (queue: {queue_size})")
                    
                elif msg_type == "handshake_ack":
                    features = data.get("features_enabled", {})
                    models = data.get("models_ready", {})
                    config = data.get("server_config", {})
                    logger.info(f"🤝 Handshake ACK: Features={features}, Models={models}")
                    
                else:
                    logger.debug(f"❓ Unknown message: {msg_type}")
                    
        except websockets.exceptions.ConnectionClosed:
            logger.info("🔌 Connection closed")
        except Exception as e:
            logger.error(f"❌ Message handling error: {e}")
            
    def generate_test_audio(self, duration_seconds=2.0, frequency=440.0):
        """Generate sine wave test audio."""
        sample_rate = 16000
        samples = int(duration_seconds * sample_rate)
        
        t = np.linspace(0, duration_seconds, samples, False)
        # Generate sine wave with some amplitude variation
        audio = 0.3 * np.sin(2 * np.pi * frequency * t)
        
        # Add some noise to make it more realistic
        noise = 0.05 * np.random.randn(samples)
        audio = audio + noise
        
        return audio.astype(np.float32)
        
    async def test_streaming(self):
        """Test real-time streaming with synthetic audio."""
        logger.info("🧪 Starting streaming test...")
        
        # Generate test audio (2 seconds)
        test_audio = self.generate_test_audio(duration_seconds=2.0, frequency=440)
        
        # Split into 30ms chunks (480 samples at 16kHz)
        chunk_size = 480  # 30ms at 16kHz
        chunks = []
        
        for i in range(0, len(test_audio), chunk_size):
            chunk = test_audio[i:i+chunk_size]
            if len(chunk) < chunk_size:
                # Pad last chunk
                padded = np.zeros(chunk_size, dtype=np.float32)
                padded[:len(chunk)] = chunk
                chunk = padded
            chunks.append(chunk)
            
        logger.info(f"📦 Generated {len(chunks)} chunks of {chunk_size} samples each")
        
        # Start message handler
        message_task = asyncio.create_task(self.handle_messages())
        
        # Send chunks in real-time (30ms intervals)
        for i, chunk in enumerate(chunks):
            await self.send_audio_chunk(chunk)
            
            # Wait 30ms to simulate real-time streaming
            await asyncio.sleep(0.03)
            
            # Log progress every 10 chunks
            if i % 10 == 0:
                logger.info(f"📈 Progress: {i+1}/{len(chunks)} chunks sent")
                
        logger.info("📤 All chunks sent, sending EOS...")
        
        # Send EOS
        await self.websocket.send(json.dumps({"type": "eos"}))
        
        # Wait for EOS response
        await asyncio.sleep(2.0)
        
        # Cancel message handler
        message_task.cancel()
        try:
            await message_task
        except asyncio.CancelledError:
            pass
            
        # Print final stats
        logger.info("📊 Final test statistics:")
        logger.info(f"   Chunks sent: {self.stats['chunks_sent']}")
        logger.info(f"   ASR interim received: {self.stats['interim_received']}")
        logger.info(f"   ASR final received: {self.stats['asr_received']}")
        logger.info(f"   SER results received: {self.stats['ser_received']}")
        
        # Evaluate test results
        if self.stats['interim_received'] > 0:
            logger.info("✅ SUCCESS: Received ASR interim results (streaming working)")
        else:
            logger.warning("⚠️ CONCERN: No ASR interim results (may not be streaming)")
            
        if self.stats['asr_received'] > 0:
            logger.info("✅ SUCCESS: Received ASR final results")
        else:
            logger.error("❌ FAILURE: No ASR final results")
            
        if self.stats['ser_received'] > 0:
            logger.info("✅ SUCCESS: Received SER results")
        else:
            logger.warning("⚠️ CONCERN: No SER results")
            
    async def cleanup(self):
        """Close WebSocket connection."""
        if self.websocket:
            await self.websocket.close()
            logger.info("🔚 Connection closed")

async def main():
    """Main test function."""
    client = StreamingTestClient()
    
    try:
        await client.connect()
        await client.test_streaming()
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        
    finally:
        await client.cleanup()

if __name__ == "__main__":
    print("🎙️ Real-time Voice Streaming Test")
    print("=" * 50)
    print("Testing fixes for:")
    print("1. ASR streaming (interim results every 300ms)")
    print("2. Proper audio format handling (PCM16 LE)")
    print("3. Session start message with feature flags")
    print("4. SER processing with minimum window requirements")
    print("=" * 50)
    
    asyncio.run(main())