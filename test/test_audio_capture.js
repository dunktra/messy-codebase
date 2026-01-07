#!/usr/bin/env node
/**
 * Test script to verify audio capture functionality
 * Opens a headless browser, connects to the UI, and tests recording
 */

const puppeteer = require('puppeteer');

async function testAudioCapture() {
  console.log('🧪 Starting Audio Capture Test...');
  
  let browser;
  try {
    // Launch browser with audio permissions
    browser = await puppeteer.launch({
      headless: false, // Keep visible for debugging
      args: [
        '--use-fake-ui-for-media-stream',
        '--use-fake-device-for-media-stream',
        '--use-file-for-fake-audio-capture=test_audio.wav',
        '--allow-running-insecure-content',
        '--disable-web-security',
        '--disable-features=VizDisplayCompositor'
      ]
    });

    const page = await browser.newPage();
    
    // Enable console logging
    page.on('console', msg => {
      const type = msg.type();
      const text = msg.text();
      if (text.includes('🎙️') || text.includes('📤') || text.includes('WebSocket') || text.includes('AudioCapture')) {
        console.log(`[BROWSER ${type.toUpperCase()}] ${text}`);
      }
    });
    
    // Navigate to the test UI
    console.log('🌐 Navigating to test UI...');
    await page.goto('http://localhost:5173');
    
    // Wait for page to load
    await page.waitForSelector('h1', { timeout: 10000 });
    console.log('✅ Page loaded successfully');
    
    // Connect to WebSocket
    console.log('🔌 Connecting to WebSocket...');
    await page.click('button:has-text("Connect")');
    
    // Wait for connection
    await page.waitForFunction(
      () => document.querySelector('[class*="text-voice-accent"]')?.textContent === 'CONNECTED',
      { timeout: 10000 }
    );
    console.log('✅ WebSocket connected');
    
    // Start recording
    console.log('🎙️ Starting recording...');
    await page.click('button:has-text("Start Recording")');
    
    // Wait for recording to start
    await page.waitForFunction(
      () => document.querySelector('[class*="text-red-600"]')?.textContent === 'RECORDING',
      { timeout: 5000 }
    );
    console.log('✅ Recording started');
    
    // Let it record for 5 seconds
    console.log('⏱️ Recording for 5 seconds...');
    await page.waitForTimeout(5000);
    
    // Stop recording
    console.log('⏹️ Stopping recording...');
    await page.click('button:has-text("Stop Recording")');
    
    // Wait for recording to stop
    await page.waitForFunction(
      () => document.querySelector('[class*="text-gray-500"]')?.textContent === 'IDLE',
      { timeout: 5000 }
    );
    console.log('✅ Recording stopped');
    
    // Check for transcript or audio chunks
    const hasTranscript = await page.evaluate(() => {
      const transcriptDiv = document.querySelector('[class*="bg-gray-50"] div');
      return transcriptDiv && transcriptDiv.textContent.trim().length > 0;
    });
    
    const debugLogs = await page.evaluate(() => {
      const logsContainer = document.querySelector('[class*="bg-black"] > div');
      return logsContainer?.textContent || '';
    });
    
    console.log(`📝 Has transcript: ${hasTranscript}`);
    console.log(`📋 Debug logs length: ${debugLogs.length} chars`);
    
    if (debugLogs.includes('📤 WS SEND: streaming frame') || debugLogs.includes('📤 WS SEND: ScriptProcessor')) {
      console.log('✅ Audio chunks were sent successfully!');
    } else if (debugLogs.includes('FILTERED')) {
      console.log('⚠️ Audio chunks were filtered (possibly too quiet)');
    } else {
      console.log('❌ No audio chunks detected in logs');
    }
    
    // Print some debug info
    if (debugLogs.length > 0) {
      console.log('\n📋 Recent debug logs:');
      const lines = debugLogs.split('\n').slice(-10);
      lines.forEach(line => {
        if (line.trim()) {
          console.log(`  ${line.trim()}`);
        }
      });
    }
    
    console.log('\n🧪 Test completed successfully!');
    
  } catch (error) {
    console.error('❌ Test failed:', error);
  } finally {
    if (browser) {
      await browser.close();
    }
  }
}

// Run the test
if (require.main === module) {
  testAudioCapture().catch(console.error);
}

module.exports = { testAudioCapture };