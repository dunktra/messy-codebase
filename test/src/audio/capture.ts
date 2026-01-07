/**
 * Audio Capture API using AudioWorklet with ScriptProcessor fallback
 * 
 * Provides startCapture() and stopCapture() functions that stream true PCM16
 * to the voice service with proper 16kHz downsampling and 150ms chunking.
 */

interface AudioChunkMessage {
  type: 'audio_chunk';
  seq: number;
  pcm16: string;
  samples: number;       // F4 FIX: Add samples count field
  sampleRate: number;    // REQUIRED by server
  format: string;        // F4 FIX: Add format field for clarity
  timeMs: number;        // REQUIRED by server
}

interface EOSMessage {
  type: 'eos';
}

// CaptureMessage union type for internal use
// type CaptureMessage = AudioChunkMessage | EOSMessage;

class AudioCapture {
  private audioContext: AudioContext | null = null;
  private mediaStream: MediaStream | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private scriptProcessor: ScriptProcessorNode | null = null;
  private isCapturing = false;
  private useWorklet = false;
  private websocket: WebSocket | null = null;
  private chunksSent = 0; // Track chunks sent
  private nextSeq = 1; // Sequence number for audio chunks
  // Recording start time (removed - not used in current implementation)
  
  // WebSocket robustness
  private isPaused = false; // Pause audio processing during reconnection
  private bufferedChunks: AudioChunkMessage[] = []; // Buffer chunks during pause
  private readonly MAX_BUFFERED_CHUNKS = 10;
  private onConnectionStateChange?: (state: 'connected' | 'disconnected' | 'reconnecting') => void;
  
  // Frame accumulation for optimal streaming
  private audioAccumulator: Int16Array | null = null;
  private readonly SAMPLE_RATE = 16000;
  private serverBufferedMs = 0; // Track server backpressure
  private isPausedBackpressure = false; // Backpressure pause state
  
  // Legacy ScriptProcessor fallback state  
  private audioBuffer: Float32Array[] = [];
  private lastChunkTime = 0;
  private readonly CHUNK_INTERVAL_MS = 20; // Reduced to 20ms for better streaming
  private readonly TARGET_SAMPLE_RATE = 16000;

  constructor() {
    this.handleWorkletMessage = this.handleWorkletMessage.bind(this);
    this.handleScriptProcessor = this.handleScriptProcessor.bind(this);
  }

  /**
   * Start audio capture and streaming to WebSocket
   */
  async startCapture(websocket: WebSocket, onConnectionStateChange?: (state: 'connected' | 'disconnected' | 'reconnecting') => void): Promise<void> {
    if (this.isCapturing) {
      console.warn('🎙️ AudioCapture: Already capturing');
      return;
    }

    this.websocket = websocket;
    this.chunksSent = 0; // Reset chunk counter
    this.nextSeq = 1; // Reset sequence number
    // Recording timing handled by individual components
    this.isPaused = false; // Reset pause state
    this.isPausedBackpressure = false; // Reset backpressure state
    this.bufferedChunks = []; // Clear buffer
    this.audioAccumulator = null; // Reset frame accumulator
    this.serverBufferedMs = 0; // Reset server buffer tracking
    this.onConnectionStateChange = onConnectionStateChange;

    try {
      // Request microphone access
      console.log('🎙️ AudioCapture: Requesting microphone access...');
      this.mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          sampleRate: 16000, // Request 16kHz but browser may ignore
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true
        }
      });
      
      console.log('🎙️ AudioCapture: Microphone access granted');
      
      // Set up track end handling
      this.mediaStream.getTracks().forEach(track => {
        track.addEventListener('ended', () => {
          console.error('🎙️ AudioCapture: MediaStreamTrack ended due to capture failure');
          this.sendClientDiagnostic('error', 'track_ended');
          this.stopCapture();
        });
      });

      // Create audio context
      this.audioContext = new AudioContext({ sampleRate: 16000 });
      const actualSampleRate = this.audioContext.sampleRate;
      
      console.log(`🎙️ AudioCapture: Audio context sample rate: ${actualSampleRate}Hz (requested 16000Hz), state: ${this.audioContext.state}`);
      
      // Ensure AudioContext is running (required after user gesture)
      if (this.audioContext.state === 'suspended') {
        console.log('🎙️ AudioCapture: AudioContext suspended, resuming...');
        await this.audioContext.resume();
        console.log(`🎙️ AudioCapture: AudioContext resumed, new state: ${this.audioContext.state}`);
      }
      
      // Create source node
      this.sourceNode = this.audioContext.createMediaStreamSource(this.mediaStream);

      // Try to use AudioWorklet first
      if (this.audioContext.audioWorklet) {
        try {
          await this.setupAudioWorklet();
          this.useWorklet = true;
          console.log('🎙️ AudioCapture: Using AudioWorklet for processing');
          
          // Wait a bit for AudioWorklet to initialize and start processing
          console.log('🎙️ AudioCapture: Waiting for AudioWorklet to initialize...');
          await new Promise(resolve => setTimeout(resolve, 500));
          console.log('🎙️ AudioCapture: AudioWorklet initialization wait complete');
          
        } catch (error) {
          console.warn('🎙️ AudioCapture: AudioWorklet failed, falling back to ScriptProcessor:', error);
          await this.setupScriptProcessor();
          this.useWorklet = false;
        }
      } else {
        console.log('🎙️ AudioCapture: AudioWorklet not supported, using ScriptProcessor');
        await this.setupScriptProcessor();
        this.useWorklet = false;
      }

      this.isCapturing = true;
      console.log('🎙️ capture started, sampleRate=16000');
      
      // Set up check for stuck recording
      setTimeout(() => {
        if (this.chunksSent === 0 && this.isCapturing) {
          console.log('⚠️ no chunks sent yet (check worklet wiring)');
        }
      }, 2000);

    } catch (error) {
      console.error('🎙️ AudioCapture: Failed to start capture:', error);
      await this.cleanup();
      throw error;
    }
  }

  /**
   * Stop audio capture and send EOS after flushing all frames
   */
  async stopCapture(): Promise<void> {
    if (!this.isCapturing) {
      console.warn('🎙️ AudioCapture: Not currently capturing');
      return;
    }

    console.log('🎙️ AudioCapture: Stopping capture...');

    // Flush any remaining accumulated samples first
    if (this.audioAccumulator && this.audioAccumulator.length > 0) {
      console.log(`🎙️ AudioCapture: Flushing ${this.audioAccumulator.length} remaining samples`);
      
      // Send remaining samples if they're significant enough  
      if (this.audioAccumulator.length >= 160) { // 10ms minimum
        // Convert PCM16 back to Float32 for unified sender
        const float32Array = new Float32Array(this.audioAccumulator.length);
        for (let i = 0; i < this.audioAccumulator.length; i++) {
          float32Array[i] = this.audioAccumulator[i] / (this.audioAccumulator[i] < 0 ? 32768 : 32767);
        }
        this.sendAudioChunk(float32Array, this.SAMPLE_RATE);
      }
      
      this.audioAccumulator = null;
    }

    if (this.useWorklet && this.workletNode) {
      // Stop worklet and wait for flush
      this.workletNode.port.postMessage({ command: 'stop' });
      
      // Wait for flush complete message
      await new Promise<void>((resolve) => {
        const handleFlushComplete = (event: MessageEvent) => {
          if (event.data.type === 'flush_complete') {
            this.workletNode!.port.removeEventListener('message', handleFlushComplete);
            resolve();
          }
        };
        this.workletNode!.port.addEventListener('message', handleFlushComplete);
        
        // Timeout after 1 second
        setTimeout(resolve, 1000);
      });
    } else {
      // Flush remaining ScriptProcessor buffer
      this.flushScriptProcessorBuffer();
    }

    // Wait a short time to ensure all frames are transmitted
    await new Promise(resolve => setTimeout(resolve, 50));

    // ALWAYS send EOS regardless of chunk count
    await this.sendEndOfSpeechAndWaitForFinalization('manual');

    await this.cleanup();
    console.log('🎙️ AudioCapture: Capture stopped');
  }

  /**
   * Setup AudioWorklet processing
   */
  private async setupAudioWorklet(): Promise<void> {
    if (!this.audioContext || !this.sourceNode) {
      throw new Error('Audio context or source node not initialized');
    }

    try {
      // Ensure AudioContext is running (not suspended) - double-check before AudioWorklet
      if (this.audioContext.state === 'suspended') {
        console.log('🎙️ AudioCapture: AudioContext still suspended before AudioWorklet, attempting to resume...');
        await this.audioContext.resume();
        console.log(`🎙️ AudioCapture: AudioContext resumed successfully, state: ${this.audioContext.state}`);
      }

      // Load worklet module (use proper path for dev server)
      const workletPath = import.meta.env.DEV 
        ? new URL('../audio/worklets/pcm16-processor.js', import.meta.url).href
        : '/assets/pcm16-processor-B1VjxfHp.js';
      
      console.log(`🎙️ AudioCapture: Loading AudioWorklet from ${workletPath}`);
      await this.audioContext.audioWorklet.addModule(workletPath);
      console.log('🎙️ AudioCapture: AudioWorklet module loaded successfully');

      // Create worklet node
      console.log('🎙️ AudioCapture: Creating AudioWorkletNode...');
      this.workletNode = new AudioWorkletNode(this.audioContext, 'pcm16-processor');
      console.log('🎙️ AudioCapture: AudioWorkletNode created');
      
      // Listen for messages from worklet
      this.workletNode.port.onmessage = this.handleWorkletMessage;
      console.log('🎙️ AudioCapture: Message handler attached');

      // Connect audio graph
      console.log('🎙️ AudioCapture: Connecting audio graph...');
      this.sourceNode.connect(this.workletNode);
      this.workletNode.connect(this.audioContext.destination);
      console.log('🎙️ AudioCapture: Audio graph connected');

      // Start processing
      console.log('🎙️ AudioCapture: Sending start command to AudioWorklet...');
      this.workletNode.port.postMessage({ command: 'start' });
      console.log('🎙️ AudioCapture: Start command sent');

    } catch (error) {
      console.error('🎙️ AudioCapture: AudioWorklet setup failed:', error);
      throw error;
    }
  }

  /**
   * Setup ScriptProcessor fallback
   */
  private async setupScriptProcessor(): Promise<void> {
    if (!this.audioContext || !this.sourceNode) {
      throw new Error('Audio context or source node not initialized');
    }

    // Create script processor (deprecated but widely supported)
    this.scriptProcessor = this.audioContext.createScriptProcessor(2048, 1, 1);
    this.scriptProcessor.onaudioprocess = this.handleScriptProcessor;

    // Connect audio graph
    this.sourceNode.connect(this.scriptProcessor);
    this.scriptProcessor.connect(this.audioContext.destination);

    // Initialize timing
    this.lastChunkTime = Date.now();
    this.audioBuffer = [];
  }

  /**
   * Handle messages from AudioWorklet
   */
  private handleWorkletMessage(event: MessageEvent): void {
    try {
      const data = event.data;
      if (!data || typeof data !== 'object') {
        console.error('🎙️ AudioCapture: Invalid worklet message data');
        return;
      }

      const { type, pcm16Buffer, message, reason, samples, valid } = data;
      
      // Only log message if it exists to avoid "undefined"
      if (message !== undefined) {
        console.log(`🎙️ AudioCapture: Received worklet message - type=${type}, message=${message}`);
      } else {
        console.log(`🎙️ AudioCapture: Received worklet message - type=${type}`);
      }

    if (type === 'status') {
      console.log(`🎙️ AudioCapture: Status update - ${message}`);
      
      // Handle auto-finalization
      if (message === 'auto_finalized' || message === 'auto_stopped_silence') {
        console.log(`🎙️ AudioCapture: AudioWorklet auto-finalized (${message})`);
        this.isCapturing = false;
        // Send EOS for auto-stop
        this.sendEndOfSpeechAndWaitForFinalization('auto_stopped_silence');
      }
      return;
    }

    if (type === 'auto_eos') {
      console.log(`🎙️ AudioCapture: Auto EOS received - reason: ${reason}`);
      this.sendEndOfSpeechAndWaitForFinalization('auto_eos');
      return;
    }

    if (type === 'chunk') {
      // Validate chunk data thoroughly
      if (!pcm16Buffer || pcm16Buffer.byteLength === 0) {
        console.error('🎙️ AudioCapture: Received chunk with empty PCM16 buffer');
        this.sendClientDiagnostic('warn', 'empty_chunk_buffer');
        return;
      }
      
      if (!valid || !samples || samples <= 0) {
        console.error('🎙️ AudioCapture: Received invalid chunk data');
        this.sendClientDiagnostic('warn', 'invalid_chunk_data');
        return;
      }

      // Validate expected sample count (320 samples for 20ms @ 16kHz)
      const expectedBytes = samples * 2; // 2 bytes per 16-bit sample
      if (pcm16Buffer.byteLength !== expectedBytes) {
        console.error(`🎙️ AudioCapture: PCM16 buffer size mismatch - expected ${expectedBytes}, got ${pcm16Buffer.byteLength}`);
        this.sendClientDiagnostic('warn', 'chunk_size_mismatch');
        return;
      }

      // Convert to base64 and validate for silence/corruption
      const b64 = this.arrayBufferToBase64(pcm16Buffer);
      if (!this.isSaneBase64Audio(b64)) {
        console.warn(`🎙️ AudioCapture: Dropping invalid/mostly-silent chunk seq=${this.nextSeq}`);
        this.sendClientDiagnostic('warn', 'invalid_chunk_dropped');
        return;
      }

      // Process directly as PCM16 without conversion back to Float32
      this.processDirectPCM16Chunk(pcm16Buffer, samples);
    }
    } catch (error) {
      console.error('🎙️ AudioCapture: Error handling worklet message:', error);
    }
  }

  /**
   * Send end-of-speech signal to WebSocket and wait for finalization
   */
  private async sendEndOfSpeechAndWaitForFinalization(reason: string): Promise<void> {
    if (!this.websocket || this.websocket.readyState !== WebSocket.OPEN) {
      console.warn('🎙️ AudioCapture: Cannot send EOS - WebSocket not ready');
      return;
    }

    const eosMessage: EOSMessage = { type: 'eos' };
    try {
      console.log(`[CANARY] client_eos_send reason="${reason}" total_chunks=${this.chunksSent}`);
      this.websocket.send(JSON.stringify(eosMessage));
      console.log(`📤 WS SEND eos (reason=${reason}, totalChunks=${this.chunksSent})`);
      
      // Wait for finalization or timeout
      const finalizationPromise = new Promise<void>((resolve) => {
        const handleMessage = (event: MessageEvent) => {
          try {
            const msg = JSON.parse(event.data);
            if (msg.type === 'finalized') {
              this.websocket?.removeEventListener('message', handleMessage);
              resolve();
            }
          } catch (e) {
            // Ignore parse errors during finalization wait
          }
        };
        this.websocket?.addEventListener('message', handleMessage);
        
        // Timeout after 3 seconds
        setTimeout(() => {
          this.websocket?.removeEventListener('message', handleMessage);
          resolve();
        }, 3000);
      });
      
      await finalizationPromise;
      console.log(`✅ finalized (totalChunks=${this.chunksSent}, lastSeq=${this.nextSeq - 1})`);
      
    } catch (error) {
      console.error('🎙️ AudioCapture: Failed to send EOS message:', error);
    }
  }

  /**
   * Pause audio processing (called during reconnection)
   */
  pauseProcessing(): void {
    console.log('⏸️ AudioCapture: Pausing audio processing');
    this.isPaused = true;
    this.onConnectionStateChange?.('reconnecting');
    
    // Pause AudioWorklet if active
    if (this.useWorklet && this.workletNode) {
      this.workletNode.port.postMessage({ command: 'pause' });
    }
  }

  /**
   * Resume audio processing (called after reconnection)
   */
  resumeProcessing(newWebSocket: WebSocket): void {
    console.log('▶️ AudioCapture: Resuming audio processing');
    this.websocket = newWebSocket;
    this.isPaused = false;
    this.onConnectionStateChange?.('connected');
    
    // Resume AudioWorklet if active
    if (this.useWorklet && this.workletNode) {
      this.workletNode.port.postMessage({ command: 'resume' });
    }
  }

  /**
   * Handle WebSocket connection loss
   */
  handleConnectionLoss(): void {
    console.log('🔌 AudioCapture: Connection lost, pausing processing');
    this.isPaused = true;
    this.onConnectionStateChange?.('disconnected');
    
    // Don't stop AudioWorklet, just pause to avoid losing state
    if (this.useWorklet && this.workletNode) {
      this.workletNode.port.postMessage({ command: 'pause' });
    }
  }

  /**
   * Handle heartbeat message with backpressure detection
   */
  handleHeartbeat(heartbeat: { stats: { bufferedMs: number; [key: string]: any } }): void {
    const { bufferedMs } = heartbeat.stats;
    this.serverBufferedMs = bufferedMs;

    // Apply backpressure if server buffer is too high
    if (bufferedMs > 1000) {
      if (!this.isPausedBackpressure) {
        console.warn(`⏸️ AudioCapture: Applying backpressure - server buffered ${this.serverBufferedMs}ms`);
        this.isPausedBackpressure = true;
      }
    } else if (bufferedMs < 500) {
      if (this.isPausedBackpressure) {
        console.log(`▶️ AudioCapture: Releasing backpressure - server buffered ${this.serverBufferedMs}ms`);
        this.isPausedBackpressure = false;
      }
    }
  }

  /**
   * Handle ScriptProcessor audio processing (fallback)
   */
  private handleScriptProcessor(event: AudioProcessingEvent): void {
    if (!this.isCapturing) return;

    const inputBuffer = event.inputBuffer;
    const channelData = inputBuffer.getChannelData(0);
    
    // Add to buffer
    this.audioBuffer.push(new Float32Array(channelData));

    const now = Date.now();
    if (now - this.lastChunkTime >= this.CHUNK_INTERVAL_MS) {
      this.processScriptProcessorChunk();
      this.lastChunkTime = now;
    }
  }

  /**
   * Process accumulated ScriptProcessor audio into a chunk
   */
  private processScriptProcessorChunk(): void {
    if (this.audioBuffer.length === 0) return;

    // Combine buffered audio
    const totalLength = this.audioBuffer.reduce((sum, buffer) => sum + buffer.length, 0);
    const combinedBuffer = new Float32Array(totalLength);
    
    let offset = 0;
    this.audioBuffer.forEach(buffer => {
      combinedBuffer.set(buffer, offset);
      offset += buffer.length;
    });

    // Calculate amplitude for logging only - DO NOT filter
    let maxAmplitude = 0;
    for (let i = 0; i < combinedBuffer.length; i++) {
      maxAmplitude = Math.max(maxAmplitude, Math.abs(combinedBuffer[i]));
    }

    // Downsample to 16kHz if needed
    const actualSampleRate = this.audioContext!.sampleRate;
    const downsampledBuffer = actualSampleRate !== this.TARGET_SAMPLE_RATE 
      ? this.downsampleTo16k(combinedBuffer, actualSampleRate)
      : combinedBuffer;

    // Normalize audio for stable emotion recognition
    const normalizedBuffer = this.normalizeAudioRMS(downsampledBuffer);

    // Send chunk using unified sender - ALWAYS send, never filter on amplitude
    if (!this.isPaused) {
      this.sendAudioChunk(normalizedBuffer, this.TARGET_SAMPLE_RATE);
      console.log(`📤 ScriptProcessor chunk sent - samples=${downsampledBuffer.length} maxAmp=${maxAmplitude.toFixed(4)} (normalized)`);
    } else if (this.bufferedChunks.length < this.MAX_BUFFERED_CHUNKS) {
      // Buffer during pause - create temp message for buffering
      const tempMessage: any = {
        type: 'audio_chunk',
        seq: this.nextSeq++,
        audioData: normalizedBuffer,
        sampleRate: this.TARGET_SAMPLE_RATE
      };
      this.bufferedChunks.push(tempMessage);
      console.log(`🔄 ScriptProcessor buffered chunk seq=${tempMessage.seq} samples=${normalizedBuffer.length} (${this.bufferedChunks.length}/${this.MAX_BUFFERED_CHUNKS})`);
    }

    // Reset buffer
    this.audioBuffer = [];
  }

  /**
   * Flush remaining ScriptProcessor buffer
   */
  private flushScriptProcessorBuffer(): void {
    if (this.audioBuffer.length > 0) {
      this.processScriptProcessorChunk();
    }
  }

  /**
   * Downsample audio to 16kHz using linear interpolation
   */
  private downsampleTo16k(samples: Float32Array, sourceSampleRate: number): Float32Array {
    if (sourceSampleRate === this.TARGET_SAMPLE_RATE) {
      return samples;
    }

    const ratio = sourceSampleRate / this.TARGET_SAMPLE_RATE;
    const outputLength = Math.floor(samples.length / ratio);
    const output = new Float32Array(outputLength);

    for (let i = 0; i < outputLength; i++) {
      const sourceIndex = i * ratio;
      const index = Math.floor(sourceIndex);
      const fraction = sourceIndex - index;

      if (index + 1 < samples.length) {
        // Linear interpolation
        output[i] = samples[index] * (1 - fraction) + samples[index + 1] * fraction;
      } else {
        output[i] = samples[index] || 0;
      }
    }

    return output;
  }


  /**
   * Normalize audio to target RMS level for stable emotion recognition
   */
  private normalizeAudioRMS(float32Array: Float32Array, targetRMS: number = 0.1): Float32Array {
    // Calculate RMS (Root Mean Square)
    let rms = 0;
    for (let i = 0; i < float32Array.length; i++) {
      rms += float32Array[i] * float32Array[i];
    }
    rms = Math.sqrt(rms / float32Array.length);
    
    // Skip normalization if RMS is too low (likely silence)
    const MIN_RMS_THRESHOLD = 0.001;
    if (rms < MIN_RMS_THRESHOLD) {
      return float32Array; // Return original if too quiet
    }
    
    // Calculate gain factor with limiting to prevent over-amplification
    const gainFactor = Math.min(targetRMS / rms, 4.0); // Max 4x amplification
    
    // Apply gain with soft limiting
    const normalized = new Float32Array(float32Array.length);
    for (let i = 0; i < float32Array.length; i++) {
      let sample = float32Array[i] * gainFactor;
      
      // Soft limiting to prevent harsh clipping
      if (Math.abs(sample) > 0.8) {
        sample = sample > 0 ? 0.8 + (sample - 0.8) * 0.2 : -0.8 + (sample + 0.8) * 0.2;
      }
      
      // Final hard clamp
      normalized[i] = Math.max(-1, Math.min(1, sample));
    }
    
    return normalized;
  }


  /**
   * Process PCM16 chunk directly from AudioWorklet with exact 20ms frames
   */
  private processDirectPCM16Chunk(pcm16Buffer: ArrayBuffer, samples: number): void {
    // Validate frame is exactly 20ms (320 samples @ 16kHz)
    const EXPECTED_SAMPLES = 320;
    let processedBuffer: ArrayBuffer;

    if (samples === EXPECTED_SAMPLES) {
      // Perfect 20ms frame
      processedBuffer = pcm16Buffer;
    } else if (samples < EXPECTED_SAMPLES) {
      // Pad short frame to 320 samples
      const paddedArray = new Int16Array(EXPECTED_SAMPLES);
      const sourceArray = new Int16Array(pcm16Buffer);
      paddedArray.set(sourceArray, 0);
      // Remaining samples are already zero-initialized
      processedBuffer = paddedArray.buffer;
      console.log(`🔧 Padded short frame: ${samples} → ${EXPECTED_SAMPLES} samples`);
    } else {
      // Truncate long frame to 320 samples
      const truncatedArray = new Int16Array(pcm16Buffer, 0, EXPECTED_SAMPLES);
      processedBuffer = truncatedArray.buffer;
      console.log(`🔧 Truncated long frame: ${samples} → ${EXPECTED_SAMPLES} samples`);
    }

    // Convert PCM16 back to Float32 for unified sender
    const int16Array = new Int16Array(processedBuffer);
    const float32Array = new Float32Array(int16Array.length);
    for (let i = 0; i < int16Array.length; i++) {
      float32Array[i] = int16Array[i] / (int16Array[i] < 0 ? 32768 : 32767);
    }

    // Send using unified function
    this.sendAudioChunk(float32Array, this.SAMPLE_RATE);
  }



  /**
   * Convert ArrayBuffer to base64 string using efficient chunking
   */
  private arrayBufferToBase64(buffer: ArrayBuffer): string {
    const bytes = new Uint8Array(buffer);
    let binary = '';
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk) as any);
    }
    return btoa(binary);
  }

  /**
   * Convert Float32 to PCM16 little-endian
   */
  private float32ToPCM16Unified(f32: Float32Array): ArrayBuffer {
    const out = new Int16Array(f32.length);
    for (let i = 0; i < f32.length; i++) {
      const s = Math.max(-1, Math.min(1, f32[i]));
      out[i] = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
    }
    return out.buffer; // little-endian
  }

  /**
   * Validate audio data for sanity checks (F3 FIX - work on actual audio data)
   */
  private isSaneBase64Audio(b64: string): boolean {
    if (!b64 || typeof b64 !== 'string') return false;
    if (b64.length < 64) return false; // too small
    
    // F3 FIX: Instead of checking base64 'A' characters (flawed approach),
    // decode and check actual audio sample values for true silence
    try {
      const binaryString = atob(b64);
      const bytes = new Uint8Array(binaryString.length);
      for (let i = 0; i < binaryString.length; i++) {
        bytes[i] = binaryString.charCodeAt(i);
      }
      
      // Convert to Int16 and check for actual silence
      const samples = new Int16Array(bytes.buffer);
      let nonZeroCount = 0;
      for (let i = 0; i < samples.length; i++) {
        if (samples[i] !== 0) nonZeroCount++;
      }
      
      // Only drop if more than 99% of samples are exactly zero (true digital silence)
      const nonZeroRatio = nonZeroCount / samples.length;
      return nonZeroRatio > 0.01; // Allow if more than 1% non-zero samples
      
    } catch (e) {
      // If decode fails, assume it's corrupted
      console.warn('Failed to decode base64 audio for validation:', e);
      return false;
    }
  }

  /**
   * Send client diagnostic message to server
   */
  private sendClientDiagnostic(level: 'info' | 'warn' | 'error', note: string): void {
    if (!this.websocket || this.websocket.readyState !== WebSocket.OPEN) {
      return;
    }
    
    try {
      const diagnostic = {
        type: 'client_diag',
        level,
        seq: this.nextSeq,
        note,
        timestamp: Date.now()
      };
      this.websocket.send(JSON.stringify(diagnostic));
      console.log(`📤 Sent diagnostic: ${level} - ${note}`);
    } catch (error) {
      console.error('Failed to send diagnostic:', error);
    }
  }

  /**
   * Unified audio chunk sender - EXACT schema expected by server
   */
  private sendAudioChunk(f32: Float32Array, sampleRate = 16000): void {
    if (!this.websocket || this.websocket.readyState !== WebSocket.OPEN) {
      console.warn('🎙️ WebSocket not ready, dropping frame');
      return;
    }

    // Convert to PCM16
    const pcmBuf = this.float32ToPCM16Unified(f32);
    const b64 = this.arrayBufferToBase64(pcmBuf);

    // Validate audio before sending
    if (!this.isSaneBase64Audio(b64)) {
      console.warn(`🎙️ Dropping invalid/mostly-silent chunk seq=${this.nextSeq}`);
      this.sendClientDiagnostic('warn', 'invalid_chunk_dropped');
      return;
    }

    // F4 FIX: Create message with exact schema as per specification
    const msg: AudioChunkMessage = {
      type: "audio_chunk",
      seq: this.nextSeq++,
      pcm16: b64,
      samples: f32.length,         // F4 FIX: integer = bytes/2
      sampleRate,                  // F4 FIX: optional but helpful
      format: "PCM16_LE",         // F4 FIX: optional but helpful  
      timeMs: Date.now()          // REQUIRED (unix ms)
    };

    try {
      this.websocket.send(JSON.stringify(msg));
      this.chunksSent++;
      
      if (this.chunksSent === 1) {
        console.log('🚀 first audio_chunk sent');
      }
      if (this.chunksSent % 10 === 0) {
        console.log(`📈 sentChunkCount=${this.chunksSent}`);
      }
      
      console.log(`[CANARY] client_audio_send seq=${msg.seq} samples=${f32.length} bytes=${(pcmBuf as any).byteLength}`);
      console.log(`📤 WS SEND audio_chunk seq=${msg.seq} bytes=${(pcmBuf as any).byteLength} samples=${f32.length}`);
    } catch (error) {
      console.error('🎙️ AudioCapture: Failed to send audio chunk:', error);
    }
  }

  /**
   * Cleanup resources
   */
  private async cleanup(): Promise<void> {
    this.isCapturing = false;

    if (this.workletNode) {
      this.workletNode.disconnect();
      this.workletNode = null;
    }

    if (this.scriptProcessor) {
      this.scriptProcessor.disconnect();
      this.scriptProcessor = null;
    }

    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
    }

    if (this.audioContext) {
      await this.audioContext.close();
      this.audioContext = null;
    }

    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach(track => track.stop());
      this.mediaStream = null;
    }

    this.audioBuffer = [];
    this.websocket = null;
  }

  /**
   * Check if currently capturing
   */
  get capturing(): boolean {
    return this.isCapturing;
  }
}

// Export singleton instance
export const audioCapture = new AudioCapture();

// Export convenience functions
export async function startCapture(websocket: WebSocket, onConnectionStateChange?: (state: 'connected' | 'disconnected' | 'reconnecting') => void): Promise<void> {
  return audioCapture.startCapture(websocket, onConnectionStateChange);
}

export async function stopCapture(): Promise<void> {
  return audioCapture.stopCapture();
}

export function isCapturing(): boolean {
  return audioCapture.capturing;
}

export function handleHeartbeat(heartbeat: { stats: { bufferedMs: number; [key: string]: any } }): void {
  return audioCapture.handleHeartbeat(heartbeat);
}
