package dev.rawstock.cam

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import java.util.Locale

/**
 * 3-tier system Gallery launcher that strictly avoids hijacking `image/heic` or `image/jpeg`
 * into messaging/social Share activities (e.g. WeChat ShareImgUI on HyperOS/MIUI).
 */
internal object GalleryLauncher {
    private val BLOCKED_PKGS = setOf(
        "com.tencent.mm", "com.tencent.mobileqq", "com.tencent.tim", "com.tencent.wework",
        "com.eg.android.alipaygphone", "com.sina.weibo", "com.xingin.xhs", "com.zhihu.android",
        "com.whatsapp", "com.alibaba.android.rimet", "com.ss.android.lark", "com.feishu.android",
        "com.baidu.netdisk", "com.tencent.qqlive", "com.smile.gifmaker"
    )

    private val KNOWN_GALLERY_PKGS = listOf(
        "com.miui.gallery",
        "com.google.android.apps.photos",
        "com.android.gallery3d",
        "com.sec.android.gallery3d",
        "com.coloros.gallery3d",
        "com.oplus.gallery",
        "com.vivo.gallery",
        "com.huawei.photos",
        "com.hihonor.photos",
        "com.oneplus.gallery",
        "com.simplemobiletools.gallery.pro",
        "org.fossify.gallery"
    )

    private fun isBlockedNonGalleryHandler(pkg: String, activityName: String): Boolean {
        val p = pkg.lowercase(Locale.US)
        val a = activityName.lowercase(Locale.US)
        if (p in BLOCKED_PKGS ||
            p.startsWith("com.ss.android.ugc") ||
            p.startsWith("org.telegram") ||
            p.startsWith("com.facebook") ||
            p.startsWith("com.instagram") ||
            p.startsWith("com.twitter") ||
            p.startsWith("com.discord")
        ) return true
        return a.contains("share") || a.contains("send") || a.contains("forward") ||
            a.contains("transmit") || a.contains("upload") || a.contains("moment") ||
            a.contains("sns") || a.contains("chat") || a.contains("wechat")
    }

    fun openPhotoUri(context: Context, uri: Uri, onError: (String) -> Unit) {
        val pm = context.packageManager
        val rawMime = context.contentResolver.getType(uri) ?: "image/*"
        val isHeif = rawMime.equals("image/heic", ignoreCase = true) ||
            rawMime.equals("image/heif", ignoreCase = true) ||
            uri.toString().endsWith(".heic", ignoreCase = true) ||
            uri.toString().endsWith(".heif", ignoreCase = true)

        // Tier 1: Explicitly route to known system Gallery packages first.
        for (pkg in KNOWN_GALLERY_PKGS) {
            val candidates = buildList {
                add(Intent(Intent.ACTION_VIEW).setDataAndType(uri, rawMime).setPackage(pkg).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION))
                if (isHeif) {
                    add(Intent(Intent.ACTION_VIEW).setDataAndType(uri, "image/*").setPackage(pkg).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION))
                }
                add(Intent("com.android.camera.action.REVIEW").setDataAndType(uri, if (isHeif) "image/*" else rawMime).setPackage(pkg).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION))
            }
            for (intent in candidates) {
                try {
                    if (intent.resolveActivity(pm) != null) {
                        context.startActivity(intent)
                        return
                    }
                } catch (_: Exception) {}
            }
        }

        // Tier 2: Query installed image viewers and explicitly blacklist chat/social/share targets.
        val probeMimes = if (isHeif) listOf("image/*", rawMime, "image/jpeg") else listOf(rawMime, "image/*")
        for (probeMime in probeMimes) {
            try {
                val probe = Intent(Intent.ACTION_VIEW).setDataAndType(uri, probeMime)
                val matches = pm.queryIntentActivities(probe, PackageManager.MATCH_DEFAULT_ONLY)
                    .filter { ri ->
                        val ai = ri.activityInfo
                        ai != null && ai.exported && ai.permission == null &&
                            !isBlockedNonGalleryHandler(ai.packageName, ai.name)
                    }
                    .sortedByDescending { ri ->
                        val p = ri.activityInfo.packageName.lowercase(Locale.US)
                        when {
                            p.contains("gallery") || p.contains("photos") || p.contains("album") -> 2
                            p.contains("media") || p.contains("viewer") || p.contains("image") -> 1
                            else -> 0
                        }
                    }
                for (cand in matches) {
                    try {
                        val launch = Intent(Intent.ACTION_VIEW).apply {
                            setDataAndType(uri, probeMime)
                            setClassName(cand.activityInfo.packageName, cand.activityInfo.name)
                            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                        }
                        context.startActivity(launch)
                        return
                    } catch (_: Exception) {}
                }
            } catch (_: Exception) {}
        }

        // Tier 3: Safe chooser fallback (NEVER bare startActivity which can jump into WeChat Share).
        try {
            val base = Intent(Intent.ACTION_VIEW).apply {
                setDataAndType(uri, if (isHeif) "image/*" else rawMime)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            context.startActivity(Intent.createChooser(base, "选择相册查看"))
        } catch (_: Exception) {
            onError("无法打开相册")
        }
    }
}
