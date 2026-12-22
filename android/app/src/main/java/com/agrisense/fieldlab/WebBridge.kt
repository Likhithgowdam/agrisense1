package com.agrisense.fieldlab

import android.Manifest
import android.annotation.SuppressLint
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.view.HapticFeedbackConstants
import android.webkit.JavascriptInterface
import androidx.core.content.ContextCompat
import androidx.core.location.LocationManagerCompat
import org.json.JSONObject
import java.util.Locale

/** window.AgriApp in the page. Methods run on a WebView thread; UI work is posted to the main thread. */
class WebBridge(private val act: MainActivity) {

    private val main = Handler(Looper.getMainLooper())
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private var pendingLocation: String? = null

    init {
        tts = TextToSpeech(act) { status -> ttsReady = status == TextToSpeech.SUCCESS }
    }

    /** Read a farmer message aloud. Returns "ok", "no-voice" (language not installed) or "not-ready". */
    @JavascriptInterface
    fun speak(text: String, languageTag: String): String {
        val t = tts ?: return "not-ready"
        if (!ttsReady) return "not-ready"
        val loc = Locale.forLanguageTag(languageTag)
        val avail = t.isLanguageAvailable(loc)
        if (avail < TextToSpeech.LANG_AVAILABLE) return "no-voice"
        t.language = loc
        t.setSpeechRate(0.95f)
        t.speak(text, TextToSpeech.QUEUE_FLUSH, null, "agrisense")
        return "ok"
    }

    @JavascriptInterface
    fun stopSpeaking() { tts?.stop() }

    @JavascriptInterface
    fun copy(text: String): Boolean {
        main.post {
            val cm = act.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            cm.setPrimaryClip(ClipData.newPlainText("AgriSense", text))
        }
        return true
    }

    /** The system share sheet (WhatsApp, SMS, Telegram, email…). */
    @JavascriptInterface
    fun share(text: String) {
        main.post {
            val send = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, text)
            act.startActivity(Intent.createChooser(send, act.getString(R.string.share_via)))
        }
    }

    @JavascriptInterface
    fun haptic(kind: String) {
        main.post {
            val c = when {
                kind == "confirm" && Build.VERSION.SDK_INT >= 30 -> HapticFeedbackConstants.CONFIRM
                kind == "reject" && Build.VERSION.SDK_INT >= 30 -> HapticFeedbackConstants.REJECT
                else -> HapticFeedbackConstants.VIRTUAL_KEY
            }
            act.web.performHapticFeedback(c)
        }
    }

    @JavascriptInterface
    fun openSettings() { main.post { act.openSettings() } }

    /** The page switched between light and dark: match the status and navigation bar icons. */
    @JavascriptInterface
    fun setTheme(theme: String) { main.post { act.setStatusBarForTheme(theme == "dark") } }

    @JavascriptInterface
    fun appVersion(): String = BuildConfig.VERSION_NAME

    /** One position fix; the answer goes to window[callback](lat, lon, error). */
    @JavascriptInterface
    fun getLocation(callback: String) {
        main.post {
            val granted = listOf(Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION)
                .any { ContextCompat.checkSelfPermission(act, it) == PackageManager.PERMISSION_GRANTED }
            if (granted) locate(callback)
            else {
                pendingLocation = callback
                act.locationPermission.launch(arrayOf(Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION))
            }
        }
    }

    fun onLocationPermission(granted: Boolean) {
        val cb = pendingLocation ?: return
        pendingLocation = null
        if (granted) locate(cb) else answer(cb, null, act.getString(R.string.location_denied))
    }

    @SuppressLint("MissingPermission")
    private fun locate(cb: String) {
        val lm = act.getSystemService(Context.LOCATION_SERVICE) as LocationManager
        if (!LocationManagerCompat.isLocationEnabled(lm)) { answer(cb, null, act.getString(R.string.location_off)); return }
        val fine = ContextCompat.checkSelfPermission(act, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
        val provider = when {                               // fused = GPS + Wi-Fi + cell towers, so it also works indoors
            Build.VERSION.SDK_INT >= 31 && lm.isProviderEnabled(LocationManager.FUSED_PROVIDER) -> LocationManager.FUSED_PROVIDER
            !fine && lm.isProviderEnabled(LocationManager.NETWORK_PROVIDER) -> LocationManager.NETWORK_PROVIDER
            fine && lm.isProviderEnabled(LocationManager.GPS_PROVIDER) -> LocationManager.GPS_PROVIDER
            lm.isProviderEnabled(LocationManager.NETWORK_PROVIDER) -> LocationManager.NETWORK_PROVIDER
            else -> { answer(cb, null, act.getString(R.string.location_off)); return }
        }
        var done = false
        val finish = { loc: Location? ->
            if (!done) {
                done = true
                val best = loc ?: lm.getLastKnownLocation(provider)
                answer(cb, best, if (best == null) act.getString(R.string.location_none) else null)
            }
        }
        main.postDelayed({ finish(null) }, 15_000)          // no fix in 15 s: use the last known one
        if (Build.VERSION.SDK_INT >= 30) {
            lm.getCurrentLocation(provider, null, act.mainExecutor) { finish(it) }
        } else {
            @Suppress("DEPRECATION")
            lm.requestSingleUpdate(provider, object : LocationListener {
                override fun onLocationChanged(location: Location) { finish(location) }
                @Deprecated("Deprecated in Java")
                override fun onStatusChanged(p: String?, s: Int, e: android.os.Bundle?) {}
                override fun onProviderEnabled(p: String) {}
                override fun onProviderDisabled(p: String) {}
            }, Looper.getMainLooper())
        }
    }

    private fun answer(cb: String, loc: Location?, error: String?) {
        val name = JSONObject.quote(cb)
        val js = if (loc != null) "window[$name]&&window[$name](${loc.latitude},${loc.longitude},null)"
                 else "window[$name]&&window[$name](null,null,${JSONObject.quote(error ?: "")})"
        main.post { act.web.evaluateJavascript(js, null) }
    }

    fun shutdown() { tts?.shutdown(); tts = null }
}
