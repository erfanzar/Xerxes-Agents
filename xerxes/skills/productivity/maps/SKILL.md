---
name: maps
description: Find places nearby, addresses, distances, travel times and directions, with no account. Use for "near me", routes and trip planning.
version: 2.0.0
author: Xerxes Agent
subcommands: [find-nearby]
tags: [maps, places, nearby, directions, travel, location, productivity]
---

# Maps

The data comes from OpenStreetMap and needs no key. It has no live traffic, no public transport and no reviews: say so when it matters. These commands need the internet, so run them with `unsandboxed: true`.

## Places nearby

```bash
xerxes skill find-nearby --near "Union Square, San Francisco" --type cafe --radius 800 --limit 10
xerxes skill find-nearby --lat 40.7580 --lon -73.9855 --type pharmacy --json
```

`--type` is an OpenStreetMap amenity and can be repeated: restaurant, cafe, bar, pharmacy, hospital, bank, atm, fuel, parking, library, dentist, cinema, post_office.

## An address or its coordinates

```bash
curl -sG "https://nominatim.openstreetmap.org/search" -A "xerxes-maps-skill" --data-urlencode "q=1600 Pennsylvania Ave, Washington DC" -d format=json -d limit=3
curl -sG "https://nominatim.openstreetmap.org/reverse" -A "xerxes-maps-skill" -d format=json -d lat=48.8584 -d lon=2.2945
```

Wait a second between calls. If several places match, ask which one is meant.

## Distance, time and directions

Look both places up first, then pass longitude before latitude:

```bash
curl -s "https://router.project-osrm.org/route/v1/driving/-122.4075,37.7880;-122.3893,37.6164?overview=false&steps=true"
```

`distance` is in metres and `duration` in seconds, without traffic. This server only knows driving. For walking, allow 12 minutes a kilometre (20 a mile) and say it is an estimate.

## Answer

Give the name, the address, the distance and the opening hours if they are listed, with a link: `https://www.google.com/maps?q=LAT,LON`. Never send the user's home address or a client's name when a street or an area is enough.
