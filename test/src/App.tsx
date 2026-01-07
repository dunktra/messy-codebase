/**
 * Voice Service Test UI - Main Application Component
 * 
 * TEST-ONLY: Minimal UI harness for testing the Emotion-Aware Voice Service
 * Implements PRD WebSocket/REST specifications for voice service integration
 */

import { useState, useEffect, useRef, useCallback } from 'react'
import { startCapture, stopCapture, isCapturing, audioCapture, handleHeartbeat } from './audio/capture'

// Configuration from environment variables
const WS_URL = import.meta.env.VITE_VOICE_SERVICE_WS || 'ws://localhost:8000/voice'
const REST_URL = import.meta.env.VITE_VOICE_SERVICE_REST || 'http://localhost:8000/api/v1'
const BEARER_TOKEN = import.meta.env.VITE_BEARER_TOKEN || 'dev_token_12345'

// WebSocket message types per PRD specification (handled by capture API)

interface ServerMessage {
  type: 'asr_interim' | 'asr_final' | 'asr_partial' | 'asr' | 'asr_result' | 'ser_result' | 'ser' | 'ready' | 'heartbeat' | 'finalized' | 'error' | 'ack' | 'status' | 'handshake_ack' | 'eos' | 'diag_ack'
  // ASR fields
  text?: string
  timestamp?: number
  partial?: boolean // For generic ASR messages
  // SER fields
  emotion?: string
  confidence?: number
  // Error message fields
  message?: string
  code?: string
  // Heartbeat fields
  stats?: any
  // ACK fields
  seq?: number
  note?: string
  // Status fields
  details?: {
    asr?: boolean
    ser?: boolean
    vad?: boolean
  }
  // Handshake fields
  features_enabled?: {
    asr?: boolean
    ser?: boolean
    vad?: boolean
    sampleRate?: number
    interim?: boolean
  }
  models_ready?: {
    asr?: boolean
    ser?: boolean
    vad?: boolean
  }
  server_config?: any
  ts?: number
  // EOS fields
  reason?: string
}

// Emotion state interface
interface EmotionState {
  emotion: string
  confidence: number
  lastUpdate: number
}

// Connection states
type ConnectionState = 'disconnected' | 'connecting' | 'connected' | 'reconnecting' | 'error'

// Recording states  
type RecordingState = 'idle' | 'recording' | 'stopping'

// Reconnection configuration
const RECONNECT_DELAYS = [1000, 2000, 4000, 8000, 16000]; // Exponential backoff: 1s, 2s, 4s, 8s, 16s
const MAX_RECONNECT_ATTEMPTS = 5;

function App() {
  // WebSocket connection state
  const [connectionState, setConnectionState] = useState<ConnectionState>('disconnected')
  const [recordingState, setRecordingState] = useState<RecordingState>('idle')
  const wsRef = useRef<WebSocket | null>(null)
  
  // Reconnection state
  const reconnectAttemptRef = useRef<number>(0)
  const reconnectTimeoutRef = useRef<NodeJS.Timeout>()
  const isManualDisconnectRef = useRef<boolean>(false)

  // UI State
  const [transcript, setTranscript] = useState<string>('')
  const [partialTranscript, setPartialTranscript] = useState<string>('')
  const [emotion, setEmotion] = useState<string>('Emotion: neutral, Confidence: 0.00') // Simple emotion string
  const [emotionState, setEmotionState] = useState<EmotionState>({
    emotion: 'neutral',
    confidence: 0,
    lastUpdate: 0
  })
  
  // Real-time event indicators
  const [lastAsrEvent, setLastAsrEvent] = useState<string>('')
  const [lastSerEvent, setLastSerEvent] = useState<string>('')

  // Debug logging for state changes
  useEffect(() => {
    console.log(`🔄 UI State - transcript changed: "${transcript}"`);
  }, [transcript])

  useEffect(() => {
    console.log(`🔄 UI State - partialTranscript changed: "${partialTranscript}"`);
  }, [partialTranscript])

  useEffect(() => {
    console.log(`🔄 UI State - emotion changed: "${emotion}"`);
  }, [emotion])

  useEffect(() => {
    console.log(`🔄 UI State - emotionState changed:`, emotionState);
  }, [emotionState])
  
  // Logs for debugging
  const [logs, setLogs] = useState<string[]>([])
  const maxLogs = 50

  // Debounce emotion updates (300-500ms as per PRD)
  const emotionDebounceRef = useRef<number>()

  // Helper function to add log entry
  const addLog = useCallback((message: string, type: 'info' | 'error' | 'warn' = 'info') => {
    const timestamp = new Date().toLocaleTimeString()
    const logEntry = `[${timestamp}] ${type.toUpperCase()}: ${message}`
    console.log(logEntry)
    
    setLogs(prev => {
      const newLogs = [logEntry, ...prev]
      return newLogs.slice(0, maxLogs)
    })
  }, [])

  // WebSocket message handler - Based on actual log message types
  const handleWebSocketMessage = useCallback((event: MessageEvent) => {
    try {
      // Raw logging first
      console.log("WS RECV (raw):", event.data);
      const msg: ServerMessage = JSON.parse(event.data);
      console.log("WS RECV (parsed):", msg);

      switch (msg.type) {
        case "handshake_ack":
          console.log("🤝 Handshake acknowledged:", msg);
          addLog(`🤝 Handshake acknowledged - ASR: ${msg.features_enabled?.asr ? '✅' : '❌'}, SER: ${msg.features_enabled?.ser ? '✅' : '❌'}, VAD: ${msg.features_enabled?.vad ? '✅' : '❌'}`, 'info');
          if (msg.models_ready) {
            addLog(`🧠 Models ready - ASR: ${msg.models_ready.asr ? '✅' : '❌'}, SER: ${msg.models_ready.ser ? '✅' : '❌'}, VAD: ${msg.models_ready.vad ? '✅' : '❌'}`, 'info');
          }
          break;

        case "eos":
          console.log("📊 EOS received:", msg);
          if (msg.stats) {
            addLog(`📊 EOS stats: ${msg.stats.totalChunks} chunks, ${msg.stats.asrEvents} ASR events, ${msg.stats.serEvents} SER events`, 'info');
          }
          break;

        case "asr_interim":
        case "asr_partial":
          console.log(`[CANARY] client_asr_interim text="${msg.text}" type=${msg.type}`);
          setPartialTranscript(msg.text || '');
          setLastAsrEvent(`${new Date().toLocaleTimeString()} - "${msg.text}" (interim)`);
          console.log(`🎤 interim: "${msg.text}"`);
          addLog(`🎤 interim: "${msg.text}"`, 'info');
          break;

        case "asr_final":
          console.log(`[CANARY] client_asr_final text="${msg.text}" type=${msg.type}`);
          setTranscript((prev) => prev + (msg.text || '') + "\n");
          setPartialTranscript('');
          setLastAsrEvent(`${new Date().toLocaleTimeString()} - "${msg.text}" (final)`);
          console.log(`🎤 FINAL: "${msg.text}"`);
          addLog(`🎤 FINAL: "${msg.text}"`, 'info');
          break;

        case "ser":
        case "ser_result":
          console.log(`[CANARY] client_ser_result emotion="${msg.emotion}" confidence=${(msg.confidence || 0).toFixed(3)} type=${msg.type}`);
          setEmotion(`Emotion: ${msg.emotion}, Confidence: ${(msg.confidence || 0).toFixed(2)}`);
          setLastSerEvent(`${new Date().toLocaleTimeString()} - ${msg.emotion} (${(msg.confidence || 0).toFixed(2)})`);
          setEmotionState({
            emotion: msg.emotion || 'neutral',
            confidence: msg.confidence || 0,
            lastUpdate: Date.now()
          });
          console.log(`🎭 emotion: ${msg.emotion} (${(msg.confidence || 0).toFixed(2)})`);
          addLog(`🎭 emotion: ${msg.emotion} (${(msg.confidence || 0).toFixed(2)})`, 'info');
          break;

        case 'heartbeat':
          console.log(`💓 heartbeat stats=${JSON.stringify(msg.stats)}`);
          reconnectAttemptRef.current = 0;
          if (msg.stats) {
            // Enhanced diagnostic display
            const stats = msg.stats;
            const diagnosticInfo = [];
            
            // Basic stats
            diagnosticInfo.push(`Chunks: ${stats.chunksIn || 0}`);
            diagnosticInfo.push(`ASR: ${stats.asr_success || 0}/${stats.asr_errors || 0}`);
            diagnosticInfo.push(`SER: ${stats.ser_success || 0}/${stats.ser_errors || 0}`);
            
            // Audio quality metrics
            if (stats.silenceDropped) diagnosticInfo.push(`Silent dropped: ${stats.silenceDropped}`);
            if (stats.invalidDropped) diagnosticInfo.push(`Invalid dropped: ${stats.invalidDropped}`);
            
            // Client diagnostics
            if (stats.clientDiagnostics && Object.keys(stats.clientDiagnostics).length > 0) {
              const clientIssues = Object.entries(stats.clientDiagnostics)
                .map(([issue, count]) => `${issue}: ${count}`)
                .join(', ');
              diagnosticInfo.push(`Client issues: ${clientIssues}`);
            }
            
            addLog(`💓 ${diagnosticInfo.join(' | ')}`, 'info');
            
            if (typeof stats.bufferedMs === 'number') {
              handleHeartbeat({ stats: msg.stats });
            }
          }
          break;

        case 'finalized':
          console.log('✅ finalized');
          addLog('✅ finalized - stream processing completed', 'info');
          // Set UI banner
          setEmotion('FINALIZED ✅');
          break;

        case "asr":
          // Handle generic ASR messages (can be partial or final based on 'partial' field)
          if (msg.partial !== false) {
            // Treat as interim/partial transcript
            setPartialTranscript(msg.text || '');
            setLastAsrEvent(`${new Date().toLocaleTimeString()} - "${msg.text}" (partial)`);
            console.log(`🎤 ASR partial: "${msg.text}"`);
            addLog(`🎤 ASR partial: "${msg.text}"`, 'info');
          } else {
            // Treat as final transcript
            setTranscript((prev) => prev + (msg.text || '') + "\n");
            setPartialTranscript('');
            setLastAsrEvent(`${new Date().toLocaleTimeString()} - "${msg.text}" (final)`);
            console.log(`🎤 ASR FINAL: "${msg.text}"`);
            addLog(`🎤 ASR FINAL: "${msg.text}"`, 'info');
          }
          break;

        case "asr_result":
          // Handle asr_result messages - treat as final transcript
          setTranscript((prev) => prev + (msg.text || '') + "\n");
          setPartialTranscript('');
          setLastAsrEvent(`${new Date().toLocaleTimeString()} - "${msg.text}" (asr_result)`);
          console.log(`🎤 ASR_RESULT: "${msg.text}"`);
          addLog(`🎤 ASR_RESULT: "${msg.text}"`, 'info');
          break;

        case "ready":
          console.log('🎙️ Server ready');
          addLog('🎙️ Server ready - handshake complete', 'info');
          break;

        case 'ack':
          console.log(`📨 ACK: seq=${msg.seq} note="${msg.note}"`);
          addLog(`📨 ACK: seq=${msg.seq} note="${msg.note}"`, 'info');
          break;

        case 'status':
          console.log(`📊 status: ${msg.message} - details: ${JSON.stringify(msg.details)}`);
          addLog(`📊 status: ${msg.message} - ASR: ${msg.details?.asr}, SER: ${msg.details?.ser}, VAD: ${msg.details?.vad}`, 'warn');
          
          // Update emotion display based on model status
          if (msg.message === 'models not ready') {
            setEmotion(`⏳ WAITING FOR MODELS - ASR: ${msg.details?.asr ? '✅' : '❌'}, SER: ${msg.details?.ser ? '✅' : '❌'}, VAD: ${msg.details?.vad ? '✅' : '❌'}`);
          } else if (msg.message === 'models ready') {
            setEmotion('🚀 MODELS READY - Processing audio...');
            addLog('🚀 All models loaded successfully, ready for real-time processing', 'info');
          }
          break;

        case 'error':
          console.log(`💥 error: ${msg.message || JSON.stringify(msg)}`);
          addLog(`💥 error: ${msg.message || JSON.stringify(msg)}`, 'error');
          break;

        case 'diag_ack':
          // F5 FIX: Handle diag_ack from server to avoid "unknown type" noise
          console.debug("Server diag ack:", msg.note, "seq", msg.seq);
          // Optionally update diagnostics badge in UI (for future enhancement)
          addLog(`📨 Server acknowledged diagnostic: ${msg.note} (seq=${msg.seq})`, 'info');
          break;

        default:
          console.log(`❓ unknown inbound type: ${msg.type}`);
          addLog(`❓ unknown inbound type: ${msg.type}`, 'warn');
      }
    } catch (err) {
      console.error("WS parse error:", err);
      addLog(`Failed to parse WebSocket message: ${err}`, 'error');
    }
  }, [addLog])

  // Connect to WebSocket with reconnection support
  const connectWebSocket = useCallback((isReconnect = false) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      addLog('Already connected', 'warn')
      return
    }

    // Clear any pending reconnection
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current)
    }
    
    if (!isReconnect) {
      isManualDisconnectRef.current = false
      reconnectAttemptRef.current = 0
    }

    setConnectionState(isReconnect ? 'reconnecting' : 'connecting')
    addLog(`${isReconnect ? 'Reconnecting' : 'Connecting'} to ${WS_URL}${isReconnect ? ` (attempt ${reconnectAttemptRef.current + 1}/${MAX_RECONNECT_ATTEMPTS})` : ''}`)
    
    const maskedToken = BEARER_TOKEN.length > 8 
      ? BEARER_TOKEN.substring(0, 4) + '***' + BEARER_TOKEN.substring(BEARER_TOKEN.length - 4)
      : '***'
    addLog(`Using token: ${maskedToken}`)
    
    const wsUrl = `${WS_URL}?token=${BEARER_TOKEN}&profile=cpu`
    const ws = new WebSocket(wsUrl)
    wsRef.current = ws

    // Add wire-tap debugging to see actual JSON sent
    const _send = ws.send.bind(ws);
    ws.send = (data: any) => {
      try { 
        console.debug("WS OUT:", typeof data === "string" ? data : JSON.stringify(data)); 
      } catch {}
      _send(data);
    };

    ws.onopen = () => {
      setConnectionState('connected')
      addLog('WebSocket connected successfully')
      reconnectAttemptRef.current = 0 // Reset reconnection attempts
      
      // Send start handshake message - exact format expected by server
      const startMessage = {
        type: "start",
        enable_asr: true,
        enable_ser: true,
        interim: true,
        sampleRate: 16000
      }
      
      console.log(`[CANARY] client_handshake_send message=${JSON.stringify(startMessage)}`);
      ws.send(JSON.stringify(startMessage))
      addLog('📤 WS SEND start')
      
      // Resume audio capture if it was paused
      if (isCapturing()) {
        audioCapture.resumeProcessing(ws)
      }
    }

    ws.onmessage = handleWebSocketMessage

    ws.onclose = (event) => {
      setConnectionState('disconnected')
      addLog(`WebSocket closed: ${event.code} ${event.reason}`)
      wsRef.current = null
      
      // Pause audio capture
      if (isCapturing()) {
        audioCapture.handleConnectionLoss()
      }
      
      // Attempt reconnection if not manually disconnected
      if (!isManualDisconnectRef.current) {
        attemptReconnection()
      }
    }

    ws.onerror = (error) => {
      setConnectionState('error')
      addLog(`WebSocket error: ${error}`, 'error')
      
      // Pause audio capture on error
      if (isCapturing()) {
        audioCapture.handleConnectionLoss()
      }
    }
  }, [handleWebSocketMessage, addLog])

  // Attempt reconnection with exponential backoff
  const attemptReconnection = useCallback(() => {
    if (isManualDisconnectRef.current || reconnectAttemptRef.current >= MAX_RECONNECT_ATTEMPTS) {
      if (reconnectAttemptRef.current >= MAX_RECONNECT_ATTEMPTS) {
        addLog(`Max reconnection attempts (${MAX_RECONNECT_ATTEMPTS}) reached. Please reconnect manually.`, 'error')
        setConnectionState('error')
      }
      return
    }

    const delay = RECONNECT_DELAYS[Math.min(reconnectAttemptRef.current, RECONNECT_DELAYS.length - 1)]
    addLog(`Reconnecting in ${delay}ms...`, 'warn')
    
    reconnectTimeoutRef.current = setTimeout(() => {
      reconnectAttemptRef.current++
      connectWebSocket(true)
    }, delay)
  }, [addLog, connectWebSocket])

  // Disconnect WebSocket
  const disconnectWebSocket = useCallback(() => {
    isManualDisconnectRef.current = true // Prevent reconnection
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current) // Cancel any pending reconnection
    }
    
    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }
    setConnectionState('disconnected')
    addLog('WebSocket disconnected manually')
  }, [addLog])

  // Start recording
  const startRecording = useCallback(async () => {
    if (connectionState !== 'connected') {
      addLog('Must be connected before recording', 'error')
      return
    }

    if (!wsRef.current) {
      addLog('WebSocket not available', 'error')
      return
    }

    try {
      setRecordingState('recording')
      addLog('Starting AudioWorklet capture...')
      
      // Pass connection state change handler to audio capture
      await startCapture(wsRef.current, (state) => {
        console.log(`🎙️ AudioCapture connection state: ${state}`)
        // Don't override UI connection state, just log for debugging
      })
      addLog('AudioWorklet recording started successfully')
    } catch (error) {
      setRecordingState('idle')
      addLog(`Recording failed: ${error}`, 'error')
    }
  }, [connectionState, addLog])

  // Stop recording
  const stopRecording = useCallback(async () => {
    if (recordingState !== 'recording') {
      addLog('Not currently recording', 'warn')
      return
    }

    setRecordingState('stopping')
    addLog('Stopping AudioWorklet capture...')

    try {
      await stopCapture()
      setRecordingState('idle')
      addLog('AudioWorklet recording stopped successfully')
    } catch (error) {
      setRecordingState('idle')
      addLog(`Stop recording failed: ${error}`, 'error')
    }
  }, [recordingState, addLog])

  // Test TTS endpoint
  const testTTS = useCallback(async () => {
    try {
      addLog('Testing TTS endpoint...')
      
      const response = await fetch(`${REST_URL}/tts`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${BEARER_TOKEN}`
        },
        body: JSON.stringify({
          text: 'Hello, this is a test of the text-to-speech system.',
          emotion: 'happy'
        })
      })

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}: ${response.statusText}`)
      }

      const arrayBuffer = await response.arrayBuffer()
      addLog(`TTS test successful: ${arrayBuffer.byteLength} bytes`)
      
      // Play the audio
      const audioContext = new AudioContext()
      const audioBuffer = await audioContext.decodeAudioData(arrayBuffer)
      const source = audioContext.createBufferSource()
      source.buffer = audioBuffer
      source.connect(audioContext.destination)
      source.start()
      
    } catch (error) {
      addLog(`TTS test failed: ${error}`, 'error')
    }
  }, [addLog])

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      disconnectWebSocket()
      if (isCapturing()) {
        stopCapture().catch(console.error)
      }
      clearTimeout(emotionDebounceRef.current)
      if (reconnectTimeoutRef.current) {
        clearTimeout(reconnectTimeoutRef.current)
      }
    }
  }, [disconnectWebSocket])

  // Get connection status styling
  const getConnectionColor = () => {
    switch (connectionState) {
      case 'connected': return 'text-voice-accent'
      case 'connecting': return 'text-voice-warning'
      case 'reconnecting': return 'text-amber-600'
      case 'error': return 'text-voice-danger'
      default: return 'text-gray-500'
    }
  }

  // Get emotion styling
  const getEmotionColor = (emotion: string) => {
    switch (emotion) {
      case 'happy': return 'bg-green-100 text-green-800'
      case 'sad': return 'bg-blue-100 text-blue-800'
      case 'anger': return 'bg-red-100 text-red-800'
      case 'neutral': return 'bg-gray-100 text-gray-800'
      default: return 'bg-purple-100 text-purple-800'
    }
  }

  return (
    <div className="min-h-screen bg-gray-50 py-8">
      <div className="max-w-4xl mx-auto px-4">
        {/* Header */}
        <div className="text-center mb-8">
          <h1 className="text-3xl font-bold text-gray-900 mb-2">
            Voice Service Test UI
          </h1>
          <p className="text-gray-600">
            TEST-ONLY: AudioWorklet-based UI harness for Emotion-Aware Voice Service
          </p>
          <div className="mt-4 flex justify-center space-x-4 text-sm">
            <span>WS: {WS_URL}</span>
            <span>REST: {REST_URL}</span>
          </div>
        </div>

        {/* Connection Status */}
        <div className="bg-white rounded-lg shadow p-6 mb-6">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-xl font-semibold">Connection</h2>
            <span className={`font-medium ${getConnectionColor()}`}>
              {connectionState.toUpperCase()}
            </span>
          </div>
          
          <div className="flex flex-wrap gap-3">
            <button
              onClick={() => connectWebSocket()}
              disabled={connectionState === 'connected' || connectionState === 'connecting' || connectionState === 'reconnecting'}
              className="bg-voice-primary hover:bg-blue-700 disabled:bg-gray-400 text-white px-4 py-2 rounded-md transition-colors"
            >
              {connectionState === 'connecting' ? 'Connecting...' : 
               connectionState === 'reconnecting' ? 'Reconnecting...' : 'Connect'}
            </button>
            
            <button
              onClick={disconnectWebSocket}
              disabled={connectionState === 'disconnected'}
              className="bg-gray-600 hover:bg-gray-700 disabled:bg-gray-400 text-white px-4 py-2 rounded-md transition-colors"
            >
              Disconnect
            </button>
            
            <button
              onClick={testTTS}
              className="bg-voice-secondary hover:bg-purple-700 text-white px-4 py-2 rounded-md transition-colors"
            >
              Test TTS
            </button>
          </div>
        </div>

        {/* Recording Controls */}
        <div className="bg-white rounded-lg shadow p-6 mb-6">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-xl font-semibold">AudioWorklet Recording</h2>
            <span className={`font-medium ${recordingState === 'recording' ? 'text-red-600' : 'text-gray-500'}`}>
              {recordingState.toUpperCase()}
            </span>
          </div>
          
          <div className="flex gap-3">
            <button
              onClick={startRecording}
              disabled={connectionState !== 'connected' || recordingState === 'recording'}
              className="bg-voice-accent hover:bg-green-700 disabled:bg-gray-400 text-white px-4 py-2 rounded-md transition-colors"
            >
              Start Recording
            </button>
            
            <button
              onClick={stopRecording}
              disabled={recordingState !== 'recording'}
              className="bg-voice-danger hover:bg-red-700 disabled:bg-gray-400 text-white px-4 py-2 rounded-md transition-colors"
            >
              Stop Recording
            </button>
          </div>
        </div>

        {/* Transcript Display */}
        <div className="bg-white rounded-lg shadow p-6 mb-6">
          <h2 className="text-xl font-semibold mb-4">Live Transcript</h2>
          
          <div className="bg-gray-50 rounded-md p-4 min-h-[120px] font-mono text-sm">
            <div className="text-gray-900 mb-2 whitespace-pre-wrap">
              {transcript}
              {partialTranscript && (
                <span className="text-blue-600 italic">
                  {partialTranscript}
                </span>
              )}
            </div>
            
            {(!transcript && !partialTranscript) && (
              <p className="text-gray-500 italic">
                Start recording to see transcript here...
              </p>
            )}
          </div>
          
          <button
            onClick={() => {
              setTranscript('')
              setPartialTranscript('')
              setEmotion('Emotion: neutral, Confidence: 0.00')
              setLastAsrEvent('')
              setLastSerEvent('')
            }}
            className="mt-3 text-sm text-gray-600 hover:text-gray-800"
          >
            Clear All
          </button>
        </div>

        {/* Emotion State */}
        <div className="bg-white rounded-lg shadow p-6 mb-6">
          <h2 className="text-xl font-semibold mb-4">Emotion State</h2>
          
          <div className="mb-4">
            <div className="text-lg font-mono text-purple-700 bg-purple-50 p-3 rounded-md">
              {emotion}
            </div>
          </div>
          
          <div className="flex items-center space-x-4">
            <div className={`px-3 py-1 rounded-full text-sm font-medium ${getEmotionColor(emotionState.emotion)}`}>
              {emotionState.emotion}
            </div>
            
            <div className="text-gray-600">
              Confidence: {(emotionState.confidence * 100).toFixed(1)}%
            </div>
            
            {emotionState.lastUpdate > 0 && (
              <div className="text-gray-500 text-sm">
                Last update: {new Date(emotionState.lastUpdate).toLocaleTimeString()}
              </div>
            )}
          </div>
          
          <div className="mt-3 bg-gray-200 rounded-full h-2">
            <div 
              className="bg-voice-primary h-2 rounded-full transition-all duration-300"
              style={{ width: `${emotionState.confidence * 100}%` }}
            />
          </div>
        </div>

        {/* Real-time Debug State */}
        <div className="bg-white rounded-lg shadow p-6 mb-6">
          <h2 className="text-xl font-semibold mb-4">Real-time Debug State</h2>
          <div className="bg-gray-50 rounded-md p-4 font-mono text-sm">
            <div className="mb-2">
              <strong>Connection:</strong> <span className={getConnectionColor()}>{connectionState}</span>
            </div>
            <div className="mb-2">
              <strong>Recording:</strong> <span className={recordingState === 'recording' ? 'text-red-600' : 'text-gray-500'}>{recordingState}</span>
            </div>
            <div className="mb-2">
              <strong>Transcript:</strong> "{transcript}" (length: {transcript.length})
            </div>
            <div className="mb-2">
              <strong>Partial:</strong> "{partialTranscript}" (length: {partialTranscript.length})
            </div>
            <div className="mb-2">
              <strong>Emotion String:</strong> <span className="text-purple-600">{emotion}</span>
            </div>
            <div className="mb-2">
              <strong>Emotion State:</strong> {emotionState.emotion} ({(emotionState.confidence * 100).toFixed(1)}%) 
              {emotionState.lastUpdate > 0 && <span className="text-gray-500 ml-2">@ {new Date(emotionState.lastUpdate).toLocaleTimeString()}</span>}
            </div>
            <div className="mb-2">
              <strong>Last ASR Event:</strong> <span className="text-blue-600">{lastAsrEvent || 'None'}</span>
            </div>
            <div className="mb-2">
              <strong>Last SER Event:</strong> <span className="text-purple-600">{lastSerEvent || 'None'}</span>
            </div>
          </div>
        </div>

        {/* Debug Logs */}
        <div className="bg-white rounded-lg shadow p-6">
          <div className="flex justify-between items-center mb-4">
            <h2 className="text-xl font-semibold">Debug Logs</h2>
            <button
              onClick={() => setLogs([])}
              className="text-sm text-gray-600 hover:text-gray-800"
            >
              Clear Logs
            </button>
          </div>
          
          <div className="bg-black text-green-400 rounded-md p-4 font-mono text-sm max-h-64 overflow-y-auto">
            {logs.length === 0 ? (
              <p className="text-gray-500">No logs yet...</p>
            ) : (
              logs.map((log, index) => (
                <div key={index} className="mb-1">
                  {log}
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  )
}

export default App
