package com.nnlab.pro

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

class ExperimentStore(context: Context) : SQLiteOpenHelper(context, "nnlab.db", null, 1) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """CREATE TABLE experiments(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                spec TEXT NOT NULL,
                config TEXT NOT NULL,
                history TEXT NOT NULL,
                metrics TEXT NOT NULL,
                checkpoint TEXT NOT NULL
            )"""
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        db.execSQL("DROP TABLE IF EXISTS experiments")
        onCreate(db)
    }

    fun insert(
        name: String,
        createdAt: Long,
        spec: String,
        config: String,
        history: String,
        metrics: String,
        checkpoint: String
    ): Long {
        val values = ContentValues().apply {
            put("name", name)
            put("created_at", createdAt)
            put("spec", spec)
            put("config", config)
            put("history", history)
            put("metrics", metrics)
            put("checkpoint", checkpoint)
        }
        return writableDatabase.insert("experiments", null, values)
    }

    fun all(): List<Experiment> {
        val out = mutableListOf<Experiment>()
        readableDatabase.rawQuery(
            "SELECT id,name,created_at,spec,config,history,metrics,checkpoint FROM experiments ORDER BY id DESC",
            null
        ).use { c ->
            while (c.moveToNext()) {
                out.add(
                    Experiment(
                        id = c.getLong(0),
                        name = c.getString(1),
                        createdAt = c.getLong(2),
                        specJson = c.getString(3),
                        configJson = c.getString(4),
                        historyJson = c.getString(5),
                        metricsJson = c.getString(6),
                        checkpointPath = c.getString(7)
                    )
                )
            }
        }
        return out
    }

    fun delete(id: Long) {
        writableDatabase.delete("experiments", "id = ?", arrayOf(id.toString()))
    }

    fun clear() {
        writableDatabase.delete("experiments", null, null)
    }
}
