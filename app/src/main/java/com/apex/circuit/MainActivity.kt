package com.apex.circuit

import android.app.Activity
import android.content.Context
import android.graphics.*
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import android.opengl.Matrix
import android.os.Bundle
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.FrameLayout
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Locale
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.*
import kotlin.random.Random

class MainActivity : Activity() {
    private lateinit var glView: GLSurfaceView
    private lateinit var renderer: RaceRenderer
    private lateinit var hudView: HudView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        hideSystemUI()

        val root = FrameLayout(this)
        renderer = RaceRenderer()
        glView = GLSurfaceView(this).apply {
            setEGLContextClientVersion(3)
            setEGLConfigChooser(8, 8, 8, 8, 24, 0)
            setRenderer(renderer)
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }

        hudView = HudView(this, renderer)
        renderer.onFrameUpdated = { hudView.postInvalidate() }

        root.addView(glView)
        root.addView(hudView)
        setContentView(root)
    }

    override fun onResume() {
        super.onResume()
        hideSystemUI()
        glView.onResume()
    }

    override fun onPause() {
        super.onPause()
        glView.onPause()
    }

    @Suppress("DEPRECATION")
    private fun hideSystemUI() {
        window.decorView.systemUiVisibility = (
            View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                or View.SYSTEM_UI_FLAG_LAYOUT_STABLE
                or View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                or View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                or View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                or View.SYSTEM_UI_FLAG_FULLSCREEN
        )
    }
}

// ============================================================================
// МАТЕМАТИКА И МОДЕЛИ ДАННЫХ
// ============================================================================
data class Vec3(var x: Float = 0f, var y: Float = 0f, var z: Float = 0f) {
    fun copyFrom(o: Vec3) { x = o.x; y = o.y; z = o.z }
    fun add(o: Vec3) = Vec3(x + o.x, y + o.y, z + o.z)
    fun sub(o: Vec3) = Vec3(x - o.x, y - o.y, z - o.z)
    fun mul(s: Float) = Vec3(x * s, y * s, z * s)
    fun dot(o: Vec3) = x * o.x + y * o.y + z * o.z
    fun length() = sqrt(x * x + y * y + z * z)
    fun lengthSq() = x * x + y * y + z * z
    fun normalized(): Vec3 {
        val l = length()
        return if (l > 1e-5f) Vec3(x / l, y / l, z / l) else Vec3()
    }
}

data class TrackSample(
    val point: Vec3,
    val tangent: Vec3,
    val right: Vec3
)

class CarState(
    val name: String,
    val color: FloatArray,
    val isPlayer: Boolean,
    val laneOffset: Float,
    val startIdx: Int,
    val skill: Float
) {
    val pos = Vec3()
    val vel = Vec3()
    var heading = 0f
    var steerAngle = 0f
    var wheelSpin = 0f
    var roll = 0f
    var pitch = 0f
    var braking = false

    var sampleIdx = startIdx
    var lap = 1
    var passedHalfway = false
    var progress = 0f
    var finished = false
    var finishTime = 0f
    var lapStartTime = 0f
    var bestLap = Float.POSITIVE_INFINITY
}

class SkidMark(
    var x: Float = 0f,
    var z: Float = 0f,
    var heading: Float = 0f,
    var active: Boolean = false
)

class SmokeParticle(
    var x: Float = 0f,
    var y: Float = 0f,
    var z: Float = 0f,
    var vx: Float = 0f,
    var vy: Float = 0f,
    var vz: Float = 0f,
    var life: Float = 0f,
    var scale: Float = 0.5f
)

enum class GameState { MENU, COUNTDOWN, RACING, FINISHED }

// ============================================================================
// ПРОЦЕДУРНЫЙ ГЕНЕРАТОР 3D-МЕШЕЙ
// ============================================================================
class Mesh(data: FloatArray) {
    val vertexCount = data.size / 8
    private val vboId: Int

    init {
        val ids = IntArray(1)
        GLES30.glGenBuffers(1, ids, 0)
        vboId = ids[0]
        val buf: FloatBuffer = ByteBuffer.allocateDirect(data.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .put(data)
        buf.position(0)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vboId)
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, data.size * 4, buf, GLES30.GL_STATIC_DRAW)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
    }

    fun bind(posLoc: Int, normLoc: Int, uvLoc: Int) {
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vboId)
        val stride = 8 * 4
        GLES30.glEnableVertexAttribArray(posLoc)
        GLES30.glVertexAttribPointer(posLoc, 3, GLES30.GL_FLOAT, false, stride, 0)
        GLES30.glEnableVertexAttribArray(normLoc)
        GLES30.glVertexAttribPointer(normLoc, 3, GLES30.GL_FLOAT, false, stride, 3 * 4)
        GLES30.glEnableVertexAttribArray(uvLoc)
        GLES30.glVertexAttribPointer(uvLoc, 2, GLES30.GL_FLOAT, false, stride, 6 * 4)
    }

    fun draw() {
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, vertexCount)
    }
}

class MeshBuilder {
    private val list = ArrayList<Float>(4096)

    fun addTri(
        p1: Vec3, p2: Vec3, p3: Vec3,
        u1: Float = 0f, v1: Float = 0f,
        u2: Float = 1f, v2: Float = 0f,
        u3: Float = 0f, v3: Float = 1f
    ) {
        val e1 = p2.sub(p1)
        val e2 = p3.sub(p1)
        val n = Vec3(
            e1.y * e2.z - e1.z * e2.y,
            e1.z * e2.x - e1.x * e2.z,
            e1.x * e2.y - e1.y * e2.x
        ).normalized()
        pushVert(p1, n, u1, v1)
        pushVert(p2, n, u2, v2)
        pushVert(p3, n, u3, v3)
    }

    fun addQuad(
        p1: Vec3, p2: Vec3, p3: Vec3, p4: Vec3,
        u1: Float = 0f, v1: Float = 0f,
        u2: Float = 1f, v2: Float = 0f,
        u3: Float = 1f, v3: Float = 1f,
        u4: Float = 0f, v4: Float = 1f
    ) {
        addTri(p1, p2, p3, u1, v1, u2, v2, u3, v3)
        addTri(p1, p3, p4, u1, v1, u3, v3, u4, v4)
    }

    fun addBox(cx: Float, cy: Float, cz: Float, sx: Float, sy: Float, sz: Float) {
        val hx = sx * 0.5f
        val hy = sy * 0.5f
        val hz = sz * 0.5f
        val p000 = Vec3(cx - hx, cy - hy, cz - hz)
        val p100 = Vec3(cx + hx, cy - hy, cz - hz)
        val p110 = Vec3(cx + hx, cy + hy, cz - hz)
        val p010 = Vec3(cx - hx, cy + hy, cz - hz)
        val p001 = Vec3(cx - hx, cy - hy, cz + hz)
        val p101 = Vec3(cx + hx, cy - hy, cz + hz)
        val p111 = Vec3(cx + hx, cy + hy, cz + hz)
        val p011 = Vec3(cx - hx, cy + hy, cz + hz)

        addQuad(p001, p101, p111, p011) // Front +Z
        addQuad(p100, p000, p010, p110) // Back -Z
        addQuad(p011, p111, p110, p010) // Top +Y
        addQuad(p000, p100, p101, p001) // Bottom -Y
        addQuad(p101, p100, p110, p111) // Right +X
        addQuad(p000, p001, p011, p010) // Left -X
    }

    fun addWheelCylinder(radius: Float, width: Float, segments: Int = 18) {
        val hw = width * 0.5f
        for (i in 0 until segments) {
            val a0 = (i.toFloat() / segments) * (2f * PI.toFloat())
            val a1 = ((i + 1).toFloat() / segments) * (2f * PI.toFloat())
            val y0 = sin(a0) * radius
            val z0 = cos(a0) * radius
            val y1 = sin(a1) * radius
            val z1 = cos(a1) * radius

            val l0 = Vec3(-hw, y0, z0)
            val l1 = Vec3(-hw, y1, z1)
            val r0 = Vec3(hw, y0, z0)
            val r1 = Vec3(hw, y1, z1)

            addQuad(l0, r0, r1, l1)
            addTri(Vec3(-hw, 0f, 0f), l0, l1)
            addTri(Vec3(hw, 0f, 0f), r1, r0)
        }
    }

    private fun pushVert(p: Vec3, n: Vec3, u: Float, v: Float) {
        list.add(p.x); list.add(p.y); list.add(p.z)
        list.add(n.x); list.add(n.y); list.add(n.z)
        list.add(u); list.add(v)
    }

    fun build(): Mesh = Mesh(list.toFloatArray())
}

// ============================================================================
// OPENGL ES 3.0 РЕНДЕРЕР, ФИЗИКА И ИИ
// ============================================================================
class RaceRenderer : GLSurfaceView.Renderer {
    companion object {
        const val TOTAL_LAPS = 3
        const val TRACK_WIDTH = 16.5f
        const val BARRIER_OFFSET = TRACK_WIDTH * 0.5f + 1.5f
        const val TRACK_SEGMENTS = 440
    }

    // Управление от HUD
    @Volatile var inputLeft = false
    @Volatile var inputRight = false
    @Volatile var inputGas = false
    @Volatile var inputBrake = false
    @Volatile var inputDrift = false

    @Volatile var gameState = GameState.MENU
    @Volatile var countdownValue = 3
    var onFrameUpdated: (() -> Unit)? = null

    val trackSamples = ArrayList<TrackSample>(TRACK_SEGMENTS)
    val cars = ArrayList<CarState>(4)
    var playerCar: CarState? = null

    private var raceStartTime = 0L
    private var lastNanoTime = System.nanoTime()
    private var countdownStartTime = 0L
    var elapsedRaceSec = 0f

    // OpenGL ресурсы
    private var program = 0
    private var uMvpLoc = 0
    private var uModelLoc = 0
    private var uColorLoc = 0
    private var uUseTexLoc = 0
    private var uEmissiveLoc = 0
    private var uFogColorLoc = 0
    private var uCamPosLoc = 0
    private var aPosLoc = 0
    private var aNormLoc = 0
    private var aUvLoc = 0

    private var asphaltTex = 0
    private var curbTex = 0

    private lateinit var groundMesh: Mesh
    private lateinit var roadMesh: Mesh
    private lateinit var curbMesh: Mesh
    private lateinit var barrierMesh: Mesh
    private lateinit var propsMesh: Mesh
    private lateinit var carBodyMesh: Mesh
    private lateinit var carGlassMesh: Mesh
    private lateinit var carDarkMesh: Mesh
    private lateinit var carHeadlightMesh: Mesh
    private lateinit var carTaillightMesh: Mesh
    private lateinit var wheelMesh: Mesh
    private lateinit var skidMesh: Mesh
    private lateinit var smokeMesh: Mesh

    private val skidMarks = Array(260) { SkidMark() }
    private var skidCursor = 0
    private val smokeParticles = Array(55) { SmokeParticle() }

    private val projMatrix = FloatArray(16)
    private val viewMatrix = FloatArray(16)
    private val vpMatrix = FloatArray(16)
    private val modelMatrix = FloatArray(16)
    private val mvpMatrix = FloatArray(16)
    private val tempMatrix = FloatArray(16)

    private val camPos = Vec3(0f, 4f, 10f)
    private val camLook = Vec3(0f, 1f, 0f)
    private var currentFov = 62f
    private var screenAspect = 16f / 9f

    init {
        generateTrackSpline()
        resetRaceState(toMenu = true)
    }

    private fun generateTrackSpline() {
        val controlPoints = listOf(
            Vec3(0f, 0f, 0f),
            Vec3(0f, 0f, -145f),
            Vec3(40f, 0f, -235f),
            Vec3(128f, 0f, -262f),
            Vec3(215f, 0f, -208f),
            Vec3(234f, 0f, -108f),
            Vec3(166f, 0f, -44f),
            Vec3(178f, 0f, 48f),
            Vec3(248f, 0f, 118f),
            Vec3(214f, 0f, 218f),
            Vec3(108f, 0f, 242f),
            Vec3(34f, 0f, 174f),
            Vec3(0f, 0f, 92f)
        )
        val n = controlPoints.size
        trackSamples.clear()

        for (i in 0 until TRACK_SEGMENTS) {
            val u = (i.toFloat() / TRACK_SEGMENTS) * n
            val seg = floor(u).toInt() % n
            val t = u - floor(u)

            val p0 = controlPoints[(seg - 1 + n) % n]
            val p1 = controlPoints[seg]
            val p2 = controlPoints[(seg + 1) % n]
            val p3 = controlPoints[(seg + 2) % n]

            val pt = catmullRom(p0, p1, p2, p3, t)
            val ptNext = catmullRom(p0, p1, p2, p3, t + 0.01f)
            val tangent = ptNext.sub(pt).normalized()
            val right = Vec3(-tangent.z, 0f, tangent.x).normalized()
            trackSamples.add(TrackSample(pt, tangent, right))
        }
    }

    private fun catmullRom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: Float): Vec3 {
        val t2 = t * t
        val t3 = t2 * t
        fun eval(v0: Float, v1: Float, v2: Float, v3: Float): Float {
            return 0.5f * (
                (2f * v1) +
                (-v0 + v2) * t +
                (2f * v0 - 5f * v1 + 4f * v2 - v3) * t2 +
                (-v0 + 3f * v1 - 3f * v2 + v3) * t3
            )
        }
        return Vec3(eval(p0.x, p1.x, p2.x, p3.x), 0f, eval(p0.z, p1.z, p2.z, p3.z))
    }

    fun startNewRace() {
        resetRaceState(toMenu = false)
        gameState = GameState.COUNTDOWN
        countdownValue = 3
        countdownStartTime = System.nanoTime()
    }

    private fun resetRaceState(toMenu: Boolean) {
        cars.clear()
        skidMarks.forEach { it.active = false }
        smokeParticles.forEach { it.life = 0f }
        elapsedRaceSec = 0f

        val configs = listOf(
            CarState("ВЫ", floatArrayOf(0.95f, 0.14f, 0.16f), true, -3.4f, TRACK_SEGMENTS - 12, 1.0f),
            CarState("K. Volkov", floatArrayOf(0.05f, 0.65f, 0.98f), false, 3.4f, TRACK_SEGMENTS - 12, 0.96f),
            CarState("A. Miller", floatArrayOf(0.98f, 0.74f, 0.05f), false, -3.4f, TRACK_SEGMENTS - 6, 0.92f),
            CarState("D. Sato", floatArrayOf(0.05f, 0.88f, 0.45f), false, 3.4f, TRACK_SEGMENTS - 6, 0.88f)
        )

        configs.forEach { c ->
            val s = trackSamples[c.startIdx]
            c.pos.copyFrom(s.point.add(s.right.mul(c.laneOffset)))
            c.heading = atan2(s.tangent.x, s.tangent.z)
            c.progress = (c.startIdx - TRACK_SEGMENTS).toFloat()
            cars.add(c)
            if (c.isPlayer) playerCar = c
        }

        playerCar?.let { p ->
            val f = Vec3(sin(p.heading), 0f, cos(p.heading))
            camPos.copyFrom(p.pos.sub(f.mul(7.5f)).add(Vec3(0f, 3.2f, 0f)))
            camLook.copyFrom(p.pos.add(f.mul(8f)))
        }

        if (toMenu) gameState = GameState.MENU
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES30.glClearColor(0.08f, 0.10f, 0.16f, 1.0f)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)

        initShaders()
        asphaltTex = createAsphaltTexture()
        curbTex = createCurbTexture()
        buildAllMeshes()
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES30.glViewport(0, 0, width, height)
        screenAspect = width.toFloat() / max(1, height).toFloat()
    }

    override fun onDrawFrame(gl: GL10?) {
        val now = System.nanoTime()
        val frameDt = ((now - lastNanoTime) / 1_000_000_000.0).toFloat().coerceIn(0.001f, 0.05f)
        lastNanoTime = now

        updateGameLogic(now, frameDt)
        renderScene()
        onFrameUpdated?.invoke()
    }

    private fun updateGameLogic(now: Long, frameDt: Float) {
        if (gameState == GameState.COUNTDOWN) {
            val sec = (now - countdownStartTime) / 1_000_000_000.0
            when {
                sec < 0.85 -> countdownValue = 3
                sec < 1.70 -> countdownValue = 2
                sec < 2.55 -> countdownValue = 1
                else -> {
                    countdownValue = 0
                    gameState = GameState.RACING
                    raceStartTime = now
                    cars.forEach { it.lapStartTime = now }
                }
            }
        }

        if (gameState == GameState.RACING) {
            elapsedRaceSec = (now - raceStartTime) / 1_000_000_000f
        }

        // Физика 120 Гц (подшаги для максимальной плавности и точности подвески)
        val subSteps = 3
        val dt = frameDt / subSteps
        repeat(subSteps) {
            cars.forEach { updateCarPhysics(it, dt, now) }
            resolveCarCollisions()
        }

        // Обновление дыма
        smokeParticles.forEach { p ->
            if (p.life > 0f) {
                p.life -= frameDt * 1.9f
                p.x += p.vx * frameDt
                p.y += p.vy * frameDt
                p.z += p.vz * frameDt
                p.scale += frameDt * 1.4f
            }
        }

        updateCamera(frameDt)
    }

    private fun updateCarPhysics(car: CarState, dt: Float, now: Long) {
        val forward = Vec3(sin(car.heading), 0f, cos(car.heading))
        val right = Vec3(cos(car.heading), 0f, -sin(car.heading))

        var throttle = 0f
        var brake = 0f
        var steerInput = 0f
        var handbrake = false

        if (car.isPlayer && gameState == GameState.RACING && !car.finished) {
            if (inputGas) throttle = 1f
            if (inputBrake) brake = 1f
            if (inputLeft) steerInput += 1f
            if (inputRight) steerInput -= 1f
            handbrake = inputDrift
        } else if (!car.isPlayer && (gameState == GameState.RACING || gameState == GameState.FINISHED)) {
            val targetIdx = (car.sampleIdx + 14) % TRACK_SEGMENTS
            val farIdx = (car.sampleIdx + 28) % TRACK_SEGMENTS
            val sTarget = trackSamples[targetIdx]
            val sFar = trackSamples[farIdx]

            val turnSharpness = 1f - sTarget.tangent.dot(sFar.tangent)
            val targetPos = sTarget.point.add(sTarget.right.mul(car.laneOffset))
            val toTarget = targetPos.sub(car.pos)
            val desiredHeading = atan2(toTarget.x, toTarget.z)

            var diff = desiredHeading - car.heading
            while (diff > PI) diff -= (2.0 * PI).toFloat()
            while (diff < -PI) diff += (2.0 * PI).toFloat()

            steerInput = (diff * 2.6f).coerceIn(-1f, 1f)
            val speed = car.vel.length()
            val maxCornerSpeed = lerp(57f, 26f, (turnSharpness * 6.5f).coerceIn(0f, 1f)) * car.skill
            if (speed > maxCornerSpeed) {
                brake = 0.65f
            } else {
                throttle = car.skill
            }
        } else if (gameState == GameState.MENU) {
            // Демонстрационный автопилот на фоне главного меню
            val sTarget = trackSamples[(car.sampleIdx + 15) % TRACK_SEGMENTS]
            val toTarget = sTarget.point.add(sTarget.right.mul(car.laneOffset)).sub(car.pos)
            var diff = atan2(toTarget.x, toTarget.z) - car.heading
            while (diff > PI) diff -= (2.0 * PI).toFloat()
            while (diff < -PI) diff += (2.0 * PI).toFloat()
            steerInput = (diff * 2.5f).coerceIn(-1f, 1f)
            throttle = 0.72f
        }

        car.braking = brake > 0.1f || handbrake

        var forwardSpeed = car.vel.dot(forward)
        var lateralSpeed = car.vel.dot(right)

        val speedFactor = (abs(forwardSpeed) / 48f).coerceIn(0.25f, 1f)
        val maxSteer = lerp(0.54f, 0.24f, speedFactor)
        car.steerAngle = lerp(car.steerAngle, steerInput * maxSteer, (dt * 10f).coerceIn(0f, 1f))

        val engineForce = 35.0f
        val brakeForce = 48.0f
        val maxSpeed = 60.0f // ~216 км/ч

        var longAccel = 0f
        if (throttle > 0f) {
            val torque = 1f - (max(0f, forwardSpeed) / maxSpeed).pow(2.2f)
            longAccel += throttle * engineForce * max(0.15f, torque)
        }
        if (brake > 0f) {
            longAccel -= if (forwardSpeed > 1.0f) brake * brakeForce else brake * 16.0f
        }

        // Аэродинамика и сопротивление качению
        longAccel -= forwardSpeed * 0.25f + forwardSpeed * abs(forwardSpeed) * 0.0041f
        forwardSpeed += longAccel * dt

        // Угловая скорость и боковое сцепление (дрифт)
        val grip = if (handbrake) 2.3f else 8.0f
        val dirSign = if (forwardSpeed >= -0.1f) 1f else -1f
        val turnRate = (forwardSpeed / 2.65f) * sin(car.steerAngle) * dirSign
        car.heading += turnRate * dt
        lateralSpeed *= exp(-grip * dt)

        val newF = Vec3(sin(car.heading), 0f, cos(car.heading))
        val newR = Vec3(cos(car.heading), 0f, -sin(car.heading))
        car.vel.copyFrom(newF.mul(forwardSpeed).add(newR.mul(lateralSpeed)))
        car.pos.copyFrom(car.pos.add(car.vel.mul(dt)))

        // Крен и клевок подвески
        val targetRoll = (-lateralSpeed * 0.015f - car.steerAngle * (forwardSpeed / 65f) * 0.15f).coerceIn(-0.12f, 0.12f)
        val targetPitch = (-longAccel * 0.0018f).coerceIn(-0.06f, 0.06f)
        car.roll = lerp(car.roll, targetRoll, (dt * 9f).coerceIn(0f, 1f))
        car.pitch = lerp(car.pitch, targetPitch, (dt * 9f).coerceIn(0f, 1f))
        car.wheelSpin += (forwardSpeed * dt) / 0.36f

        // Следы и дым при заносе
        if (abs(lateralSpeed) > 4.4f && abs(forwardSpeed) > 9f) {
            val rl = car.pos.sub(newF.mul(1.32f)).sub(newR.mul(0.95f))
            val rr = car.pos.sub(newF.mul(1.32f)).add(newR.mul(0.95f))
            spawnSkid(rl.x, rl.z, car.heading)
            spawnSkid(rr.x, rr.z, car.heading)
            if (Random.nextFloat() < 0.25f) {
                val src = if (Random.nextBoolean()) rl else rr
                spawnSmoke(src.x, src.z)
            }
        }

        updateTrackProgressAndBarriers(car, now)
    }

    private fun updateTrackProgressAndBarriers(car: CarState, now: Long) {
        var bestIdx = car.sampleIdx
        var bestDistSq = Float.POSITIVE_INFINITY
        for (offset in -16..16) {
            val idx = (car.sampleIdx + offset + TRACK_SEGMENTS) % TRACK_SEGMENTS
            val dSq = car.pos.lengthSq() - 2 * car.pos.dot(trackSamples[idx].point) + trackSamples[idx].point.lengthSq()
            if (dSq < bestDistSq) {
                bestDistSq = dSq
                bestIdx = idx
            }
        }

        if (bestIdx > TRACK_SEGMENTS * 0.4 && bestIdx < TRACK_SEGMENTS * 0.65) {
            car.passedHalfway = true
        }
        if (car.passedHalfway && car.sampleIdx > TRACK_SEGMENTS * 0.85 && bestIdx < TRACK_SEGMENTS * 0.15) {
            car.passedHalfway = false
            if (gameState == GameState.RACING && !car.finished) {
                val lapSec = (now - car.lapStartTime) / 1_000_000_000f
                if (lapSec < car.bestLap) car.bestLap = lapSec
                car.lapStartTime = now

                if (car.lap >= TOTAL_LAPS) {
                    car.finished = true
                    car.finishTime = (now - raceStartTime) / 1_000_000_000f
                    if (car.isPlayer) finishRace(now)
                } else {
                    car.lap += 1
                }
            }
        }

        car.sampleIdx = bestIdx
        val lapBase = if (car.passedHalfway || bestIdx < TRACK_SEGMENTS * 0.5) car.lap else car.lap - 1
        car.progress = (lapBase * TRACK_SEGMENTS + bestIdx).toFloat()

        // Отбойники
        val s = trackSamples[bestIdx]
        val rel = car.pos.sub(s.point)
        val lat = rel.dot(s.right)
        val maxAllowed = BARRIER_OFFSET - 1.05f
        if (abs(lat) > maxAllowed) {
            val sign = sign(lat)
            val excess = abs(lat) - maxAllowed
            car.pos.copyFrom(car.pos.sub(s.right.mul(sign * excess)))
            val normVel = car.vel.dot(s.right) * sign
            if (normVel > 0f) {
                car.vel.copyFrom(car.vel.sub(s.right.mul(sign * normVel * 1.25f)).mul(0.92f))
            }
        }
    }

    private fun resolveCarCollisions() {
        val minDist = 2.35f
        for (i in 0 until cars.size) {
            for (j in i + 1 until cars.size) {
                val a = cars[i]
                val b = cars[j]
                val diff = b.pos.sub(a.pos)
                diff.y = 0f
                val dist = diff.length()
                if (dist > 0.001f && dist < minDist) {
                    val n = diff.mul(1f / dist)
                    val overlap = (minDist - dist) * 0.5f
                    a.pos.copyFrom(a.pos.sub(n.mul(overlap)))
                    b.pos.copyFrom(b.pos.add(n.mul(overlap)))
                    val relVel = b.vel.sub(a.vel).dot(n)
                    if (relVel < 0f) {
                        val imp = n.mul(relVel * 0.75f)
                        a.vel.copyFrom(a.vel.add(imp))
                        b.vel.copyFrom(b.vel.sub(imp))
                    }
                }
            }
        }
    }

    private fun finishRace(now: Long) {
        gameState = GameState.FINISHED
        val currentSec = (now - raceStartTime) / 1_000_000_000f
        cars.forEach { c ->
            if (!c.finished) {
                val rem = max(0f, TOTAL_LAPS * TRACK_SEGMENTS - c.progress)
                c.finishTime = currentSec + rem * 0.09f
            }
        }
    }

    private fun spawnSkid(x: Float, z: Float, heading: Float) {
        val s = skidMarks[skidCursor]
        skidCursor = (skidCursor + 1) % skidMarks.size
        s.x = x; s.z = z; s.heading = heading; s.active = true
    }

    private fun spawnSmoke(x: Float, z: Float) {
        val p = smokeParticles.firstOrNull { it.life <= 0f } ?: return
        p.x = x; p.y = 0.25f; p.z = z
        p.vx = (Random.nextFloat() - 0.5f) * 1.5f
        p.vy = 1.1f + Random.nextFloat()
        p.vz = (Random.nextFloat() - 0.5f) * 1.5f
        p.life = 1.0f
        p.scale = 0.5f
    }

    private fun updateCamera(dt: Float) {
        val p = playerCar ?: return
        val f = Vec3(sin(p.heading), 0f, cos(p.heading))
        val speed = p.vel.length()

        val targetFov = 60f + (speed * 0.34f).coerceIn(0f, 18f)
        currentFov = lerp(currentFov, targetFov, (dt * 6f).coerceIn(0f, 1f))
        Matrix.perspectiveM(projMatrix, 0, currentFov, screenAspect, 0.4f, 650f)

        val desiredPos = p.pos.sub(f.mul(6.7f)).add(Vec3(0f, 2.75f, 0f))
        val desiredLook = p.pos.add(f.mul(8.5f)).add(Vec3(0f, 1.1f, 0f))

        val tPos = (dt * 11f).coerceIn(0f, 1f)
        val tLook = (dt * 15f).coerceIn(0f, 1f)
        camPos.x = lerp(camPos.x, desiredPos.x, tPos)
        camPos.y = lerp(camPos.y, desiredPos.y, tPos)
        camPos.z = lerp(camPos.z, desiredPos.z, tPos)
        camLook.x = lerp(camLook.x, desiredLook.x, tLook)
        camLook.y = lerp(camLook.y, desiredLook.y, tLook)
        camLook.z = lerp(camLook.z, desiredLook.z, tLook)

        Matrix.setLookAtM(viewMatrix, 0, camPos.x, camPos.y, camPos.z, camLook.x, camLook.y, camLook.z, 0f, 1f, 0f)
        Matrix.multiplyMM(vpMatrix, 0, projMatrix, 0, viewMatrix, 0)
    }

    // ========================================================================
    // РЕНДЕРИНГ СЦЕНЫ
    // ========================================================================
    private fun renderScene() {
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
        GLES30.glUseProgram(program)
        GLES30.glUniform3f(uFogColorLoc, 0.08f, 0.10f, 0.16f)
        GLES30.glUniform3f(uCamPosLoc, camPos.x, camPos.y, camPos.z)

        // Земля и трасса
        Matrix.setIdentityM(modelMatrix, 0)
        drawMesh(groundMesh, 0.10f, 0.13f, 0.11f, 1f, 0, 0f)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, asphaltTex)
        drawMesh(roadMesh, 1f, 1f, 1f, 1f, 1, 0f)

        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, curbTex)
        drawMesh(curbMesh, 1f, 1f, 1f, 1f, 1, 0f)

        drawMesh(barrierMesh, 0.42f, 0.50f, 0.56f, 1f, 0, 0f)
        drawMesh(propsMesh, 0.22f, 0.25f, 0.30f, 1f, 0, 0.15f)

        // Следы шин
        skidMarks.forEach { s ->
            if (s.active) {
                Matrix.setIdentityM(modelMatrix, 0)
                Matrix.translateM(modelMatrix, 0, s.x, 0.035f, s.z)
                Matrix.rotateM(modelMatrix, 0, Math.toDegrees(s.heading.toDouble()).toFloat(), 0f, 1f, 0f)
                drawMesh(skidMesh, 0.04f, 0.04f, 0.05f, 0.55f, 0, 0f)
            }
        }

        // Автомобили
        val wheelOffsets = arrayOf(
            floatArrayOf(-0.96f, 0.36f, 1.32f),
            floatArrayOf(0.96f, 0.36f, 1.32f),
            floatArrayOf(-0.96f, 0.36f, -1.32f),
            floatArrayOf(0.96f, 0.36f, -1.32f)
        )

        cars.forEach { car ->
            val degHeading = Math.toDegrees(car.heading.toDouble()).toFloat()
            val degRoll = Math.toDegrees(car.roll.toDouble()).toFloat()
            val degPitch = Math.toDegrees(car.pitch.toDouble()).toFloat()

            // Кузов с наклоном подвески
            Matrix.setIdentityM(modelMatrix, 0)
            Matrix.translateM(modelMatrix, 0, car.pos.x, 0f, car.pos.z)
            Matrix.rotateM(modelMatrix, 0, degHeading, 0f, 1f, 0f)
            Matrix.rotateM(modelMatrix, 0, degPitch, 1f, 0f, 0f)
            Matrix.rotateM(modelMatrix, 0, degRoll, 0f, 0f, 1f)

            drawMesh(carBodyMesh, car.color[0], car.color[1], car.color[2], 1f, 0, 0f)
            drawMesh(carGlassMesh, 0.06f, 0.09f, 0.15f, 1f, 0, 0f)
            drawMesh(carDarkMesh, 0.10f, 0.11f, 0.14f, 1f, 0, 0f)
            drawMesh(carHeadlightMesh, 0.90f, 0.98f, 1.0f, 1f, 0, 0.85f)
            if (car.braking) {
                drawMesh(carTaillightMesh, 1.0f, 0.10f, 0.15f, 1f, 0, 0.9f)
            } else {
                drawMesh(carTaillightMesh, 0.45f, 0.02f, 0.02f, 1f, 0, 0.2f)
            }

            // 4 колеса
            val degSteer = Math.toDegrees(car.steerAngle.toDouble()).toFloat()
            val degSpin = Math.toDegrees(car.wheelSpin.toDouble()).toFloat()
            wheelOffsets.forEachIndexed { idx, wOff ->
                Matrix.setIdentityM(modelMatrix, 0)
                Matrix.translateM(modelMatrix, 0, car.pos.x, 0f, car.pos.z)
                Matrix.rotateM(modelMatrix, 0, degHeading, 0f, 1f, 0f)
                Matrix.translateM(modelMatrix, 0, wOff[0], wOff[1], wOff[2])
                if (idx < 2) {
                    Matrix.rotateM(modelMatrix, 0, degSteer, 0f, 1f, 0f)
                }
                Matrix.rotateM(modelMatrix, 0, degSpin, 1f, 0f, 0f)
                drawMesh(wheelMesh, 0.08f, 0.08f, 0.09f, 1f, 0, 0f)
            }
        }

        // Дым из-под колёс
        smokeParticles.forEach { p ->
            if (p.life > 0f) {
                Matrix.setIdentityM(modelMatrix, 0)
                Matrix.translateM(modelMatrix, 0, p.x, p.y, p.z)
                Matrix.scaleM(modelMatrix, 0, p.scale, p.scale, p.scale)
                drawMesh(smokeMesh, 0.88f, 0.88f, 0.92f, (p.life * 0.35f).coerceIn(0f, 1f), 0, 0.3f)
            }
        }
    }

    private fun drawMesh(mesh: Mesh, r: Float, g: Float, b: Float, a: Float, useTex: Int, emissive: Float) {
        Matrix.multiplyMM(tempMatrix, 0, vpMatrix, 0, modelMatrix, 0)
        System.arraycopy(tempMatrix, 0, mvpMatrix, 0, 16)
        GLES30.glUniformMatrix4fv(uMvpLoc, 1, false, mvpMatrix, 0)
        GLES30.glUniformMatrix4fv(uModelLoc, 1, false, modelMatrix, 0)
        GLES30.glUniform4f(uColorLoc, r, g, b, a)
        GLES30.glUniform1i(uUseTexLoc, useTex)
        GLES30.glUniform1f(uEmissiveLoc, emissive)
        mesh.bind(aPosLoc, aNormLoc, aUvLoc)
        mesh.draw()
    }

    private fun buildAllMeshes() {
        // Земля
        val gb = MeshBuilder()
        gb.addQuad(Vec3(-700f, 0f, -700f), Vec3(700f, 0f, -700f), Vec3(700f, 0f, 700f), Vec3(-700f, 0f, 700f))
        groundMesh = gb.build()

        // Трасса, поребрики и отбойники
        val rb = MeshBuilder()
        val cb = MeshBuilder()
        val bb = MeshBuilder()
        val pb = MeshBuilder()

        val halfW = TRACK_WIDTH * 0.5f
        for (i in 0 until TRACK_SEGMENTS) {
            val s0 = trackSamples[i]
            val s1 = trackSamples[(i + 1) % TRACK_SEGMENTS]
            val v0 = i.toFloat() * 0.25f
            val v1 = (i + 1).toFloat() * 0.25f

            val rL0 = s0.point.sub(s0.right.mul(halfW)).add(Vec3(0f, 0.02f, 0f))
            val rR0 = s0.point.add(s0.right.mul(halfW)).add(Vec3(0
